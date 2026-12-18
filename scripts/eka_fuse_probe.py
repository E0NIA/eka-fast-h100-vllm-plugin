"""eka_fuse_probe.py -- groundwork for the batch-100 BF16 fusion work.

1. dumps source files to /vol/out/src/ (pull with `modal volume get eka1 out/src <local>`):
   the patched EKA vLLM model, the hotpatch script, and the vLLM pieces the fusions hook into
2. eager torch.profiler pass at batch 100 (100 prompts x ~250 tokens, 12 new tokens) with Python stacks:
   every GPU kernel is charged to the CPU op + Python line that launched it, so the ~260 small "glue" launches
   per decode step found by eka_profile_b100.py can be traced to their source lines.
Run from this folder:   modal run eka_fuse_probe.py::main      (~10 min of one H100)
"""
import os
import shutil
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"


def _bake():
    from huggingface_hub import snapshot_download
    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run([sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"], cwd=os.path.join(p, "vllm_patch"),
                   check=True)


image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .apt_install("git")
         .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow")
         .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
         .pip_install("torchcodec==0.17.0+cu126", index_url="https://download.pytorch.org/whl/cu126",
                      extra_options="--no-deps --force-reinstall")
         .run_function(_bake)
         .pip_install("pandas", "datasets")
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda",
               "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}))
app = modal.App("eka1-fuse-probe")

SRC = ["model_executor/models/eka_v1.py",
       "model_executor/layers/fused_moe/layer.py",
       "model_executor/layers/fused_moe/fused_moe.py",
       "model_executor/layers/fused_moe/router/",
       "model_executor/layers/fused_moe/runner/",
       "model_executor/layers/fused_moe/shared_fused_moe.py",
       "model_executor/layers/fused_moe/unquantized_fused_moe_method.py",
       "model_executor/layers/fused_moe/oracle/",
       "model_executor/layers/mamba/mamba_mixer2.py",
       "model_executor/layers/mamba/ops/mamba_ssm.py",
       "model_executor/layers/mamba/ops/causal_conv1d.py",
       "model_executor/layers/mamba/ops/ssu_dispatch.py",
       "model_executor/layers/mamba/ops/layernorm_gated.py",
       "model_executor/layers/linear.py",
       "model_executor/layers/logits_processor.py",
       "model_executor/layers/mla.py",
       "v1/sample/sampler.py",
       "v1/sample/ops/topk_topp_sampler.py",
       "v1/attention/backends/mla/flashmla.py",
       "v1/attention/backends/mla/flashattn_mla.py",
       "v1/attention/backends/registry.py",
       "platforms/cuda.py",
       "config/attention.py",
       "envs.py",
       "_custom_ops.py"]


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def probe():
    import vllm
    VOL.reload()
    base = os.path.dirname(vllm.__file__)
    out = "/vol/out/src"
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    for rel in SRC:
        p = os.path.join(base, rel)
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(out, "vllm", rel), ignore=shutil.ignore_patterns("*.pyc", "__pycache__",
                                                                                              "*.json"))
        elif os.path.exists(p):
            os.makedirs(os.path.dirname(os.path.join(out, "vllm", rel)), exist_ok=True)
            shutil.copy(p, os.path.join(out, "vllm", rel))
        else:
            print("missing", rel, flush=True)
    shutil.copytree(os.path.join(CODE_DIR, "vllm_patch"), os.path.join(out, "vllm_patch"),
                    ignore=shutil.ignore_patterns("*.pyc", "__pycache__"))
    for f in os.listdir(CODE_DIR):
        if f.endswith(".py") or f == "config.json":
            shutil.copy(os.path.join(CODE_DIR, f), os.path.join(out, "repo_" + f))
    print(subprocess.run(["find", out, "-type", "f"], capture_output=True, text=True).stdout, flush=True)
    print(subprocess.run(["grep", "-rn", "EkaV1\\|eka_v1", base, "--include=*.py", "-l"], capture_output=True,
                         text=True).stdout, flush=True)
    VOL.commit()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    rc = subprocess.run([sys.executable, "-u", "-c", "import eka_fuse_probe as m; m.prof_body()"], cwd="/root")
    VOL.commit()
    assert rc.returncode == 0


def prof_body():
    import collections
    import torch
    from vllm import LLM, SamplingParams
    llm = LLM("/vol/repo", trust_remote_code=True, dtype="bfloat16", enforce_eager=True, compilation_config=0,
              max_model_len=2048, max_num_seqs=128, gpu_memory_utilization=0.88, seed=0)
    words = "The monsoon reached the western coast early this year, and farmers began sowing paddy. "
    prompts = [{"prompt_token_ids": [1000 + (i * 37 + j * 11) % 50000 for j in range(250)]} for i in range(100)]
    sp = SamplingParams(max_tokens=12, temperature=1.0, ignore_eos=True, seed=0)
    llm.generate(prompts[:8], SamplingParams(max_tokens=4, ignore_eos=True), use_tqdm=False)
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], with_stack=True, record_shapes=False) as p:
        llm.generate(prompts, sp, use_tqdm=False)
    torch.cuda.synchronize()
    steps = 12
    rows = []
    for e in p.key_averages(group_by_stack_n=6):
        dt = getattr(e, "self_device_time_total", None)
        if dt is None:
            dt = getattr(e, "self_cuda_time_total", 0)
        if dt and dt > 0:
            stack = [s for s in (e.stack or []) if "site-packages/torch/" not in s][:4]
            rows.append((dt, e.count, e.key, stack))
    rows.sort(key=lambda r: -r[0])
    print("\n==== GPU time by launching op + python stack (eager, 1 prefill of 25K tokens + 11 decode steps at "
          "batch 100; us totals and launches per step)", flush=True)
    for dt, cnt, key, stack in rows[:140]:
        print("%9.0f us %7.1f/step  %-40s | %s" % (dt, cnt / steps, key[:40], " <- ".join(
            s.split("site-packages/")[-1][:90] for s in stack)), flush=True)
    by = collections.Counter()
    for dt, cnt, key, stack in rows:
        by[stack[0].split("site-packages/")[-1] if stack else "?"] += dt
    print("\n==== GPU time by first python frame", flush=True)
    for k, v in by.most_common(60):
        print("%9.0f us  %s" % (v, k[:150]), flush=True)
    p.export_chrome_trace("/vol/out/src/eager_b100_trace.json")


@app.local_entrypoint()
def main():
    probe.remote()
