"""eka_dtype_audit.py -- what is BF16 and what is FP32 in the stock EKA-1 vLLM BF16 run (vLLM 0.31.0 + Soket patch,
same image as eka_long_gen.py / eka_profile_b100.py).

GPU job `audit` (in-process engine, eager so every op is visible):
  A. every parameter / buffer: dtype and bytes, grouped by role (layer index folded)
  B. every cache tensor the runner allocated (MLA KV, Mamba conv / SSM state) + cache_config / model dtype
  C. op census: a TorchDispatchMode records every dispatched op (aten and vLLM custom ops) with input/output
     dtypes and the innermost module class it ran in, separately for the prefill step and the decode steps
  D. source lines that force FP32 inside kernels/modules a dispatch trace cannot see into (accumulators etc.)
CPU job `kernel_dtypes`: dtype hints in the kernel names of the nsys captures saved by eka_profile_b100.py.
Run from this folder:   modal run eka_dtype_audit.py::main          (~10 min of one H100)
                        modal run eka_dtype_audit.py::kernels       (CPU, after the profile run)
Caveat: eager mode uses vLLM's custom-op path (e.g. fused_add_rms_norm CUDA op); the CUDA-graph/compiled serving
path may lower the same layer to Inductor/Triton code instead. The dtypes in and out are the same by design.
"""
import os
import re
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
app = modal.App("eka1-dtype-audit")


def role(name):
    n = re.sub(r"\.\d+\.", ".#.", name)
    n = re.sub(r"experts\.#\.", "experts.E.", n)
    return n


def short(dt):
    return str(dt).replace("torch.", "")


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def audit():
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    rc = subprocess.run([sys.executable, "-u", "-c", "import eka_dtype_audit as m; m.audit_body()"], cwd="/root")
    assert rc.returncode == 0, rc.returncode


def audit_body():
    import torch
    from collections import Counter, defaultdict
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
    from vllm import LLM, SamplingParams
    llm = LLM("/vol/repo", trust_remote_code=True, dtype="bfloat16", enforce_eager=True, compilation_config=0,
              max_model_len=4096, max_num_seqs=8, gpu_memory_utilization=0.85, seed=0)
    try:
        runner = llm.collective_rpc(lambda w: w.model_runner)[0]
    except Exception as e:
        print("collective_rpc failed (%r); walking attributes" % e, flush=True)
        runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    model = runner.model
    vc = runner.vllm_config

    print("\n==== B. CONFIG", flush=True)
    print("model_config.dtype:", vc.model_config.dtype, flush=True)
    print("cache_config:", vc.cache_config, flush=True)
    for k in dir(vc.cache_config):
        if "dtype" in k.lower() and not k.startswith("_"):
            print("  cache_config.%s = %r" % (k, getattr(vc.cache_config, k)), flush=True)
    hf = vc.model_config.hf_config
    for k in dir(hf):
        if ("dtype" in k.lower() or "fp32" in k.lower() or "float32" in k.lower()) and not k.startswith("_"):
            try:
                print("  hf_config.%s = %r" % (k, getattr(hf, k)), flush=True)
            except Exception:
                pass

    print("\n==== A. PARAMETERS AND BUFFERS (layer index folded to #, expert index to E)", flush=True)
    agg = defaultdict(lambda: [0, 0, set()])
    tot = Counter()
    for kind, it in (("param", model.named_parameters()), ("buffer", model.named_buffers())):
        for n, p in it:
            key = (kind, role(n), short(p.dtype))
            a = agg[key]
            a[0] += 1
            a[1] += p.numel() * p.element_size()
            a[2].add(tuple(p.shape))
            tot[short(p.dtype)] += p.numel() * p.element_size()
    print("  %-7s %-78s %-9s %6s %10s  %s" % ("kind", "name", "dtype", "count", "MiB", "shape(s)"))
    for (kind, n, dt), (c, b, shp) in sorted(agg.items(), key=lambda x: (x[0][2] == "bfloat16", -x[1][1])):
        print("  %-7s %-78s %-9s %6d %10.2f  %s" % (kind, n[:78], dt, c, b / 2**20, sorted(shp)[:2]), flush=True)
    print("  TOTAL by dtype:", {k: "%.2f GiB" % (v / 2**30) for k, v in tot.items()}, flush=True)

    print("\n==== B. CACHE TENSORS ALLOCATED BY THE RUNNER", flush=True)
    seen = Counter()
    sizes = Counter()

    def walk(x, path):
        if isinstance(x, torch.Tensor):
            seen[(path, tuple(x.shape), short(x.dtype))] += 1
            sizes[short(x.dtype)] += x.numel() * x.element_size()
        elif isinstance(x, (list, tuple)):
            for i, y in enumerate(x):
                walk(y, path + "[%d]" % i if len(x) < 4 else path + "[i]")
        elif isinstance(x, dict):
            for k, y in x.items():
                walk(y, path + "." + re.sub(r"\.\d+\.", ".#.", str(k)))
    for attr in ("kv_caches", "kv_cache", "_kv_caches"):
        if hasattr(runner, attr):
            walk(getattr(runner, attr), attr)
    for n, mod in model.named_modules():
        kc = getattr(mod, "kv_cache", None)
        if kc is not None:
            walk(kc, "module:" + type(mod).__name__)
    for (path, shp, dt), c in sorted(seen.items()):
        print("  %-60s x%-3d %-9s %s" % (path[:60], c, dt, shp), flush=True)
    print("  cache bytes by dtype (may double-count views):", {k: "%.2f GiB" % (v / 2**30) for k, v in sizes.items()})

    print("\n==== C. OP CENSUS (one prefill step of 4 x ~300 tokens, then decode steps at batch 4)", flush=True)
    stack, state = [], {"phase": "other", "steps": Counter()}

    def pre(mod, args, kwargs=None):
        stack.append(type(mod).__name__)

    def post(mod, args, out):
        if stack:
            stack.pop()

    def top_pre(mod, args, kwargs):
        ids = kwargs.get("input_ids") if kwargs else None
        if ids is None and args:
            ids = args[0]
        nt = ids.shape[0] if isinstance(ids, torch.Tensor) else -1
        state["phase"] = "prefill" if nt > 8 else "decode"
        state["steps"][state["phase"]] += 1

    hooks = [model.register_forward_pre_hook(top_pre, with_kwargs=True)]
    mods = [model] + ([runner.sampler] if isinstance(getattr(runner, "sampler", None), torch.nn.Module) else [])
    for m in mods:
        for sub in m.modules():
            hooks.append(sub.register_forward_pre_hook(pre))
            hooks.append(sub.register_forward_hook(post))
    census = Counter()

    def dts(x):
        return tuple(sorted({short(t.dtype) for t in tree_leaves(x) if isinstance(t, torch.Tensor)}))

    class Census(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            where = stack[-1] if stack else "<runner/sampler glue>"
            if not stack and state["phase"] == "decode":
                where = "<outside model: sampler/glue>"
            census[(state["phase"], where, str(func.overloadpacket.__name__) if hasattr(func, "overloadpacket")
                    else str(func), dts((args, kwargs)), dts(out))] += 1
            return out

    words = ("The history of Indian classical music spans several centuries and regional traditions. " * 30)
    prompts = [words[: 1200 + 200 * i] for i in range(4)]
    llm.generate(prompts[:1], SamplingParams(max_tokens=2, temperature=0))          # warm (not recorded)
    state["steps"].clear()
    with Census():
        outs = llm.generate(prompts, SamplingParams(max_tokens=5, temperature=1.0, top_p=0.95, seed=0))
    for h in hooks:
        h.remove()
    print("  forward steps seen:", dict(state["steps"]), "| sample:", repr(outs[0].outputs[0].text[:80]), flush=True)
    for ph in ("prefill", "decode", "other"):
        rows = [(k, c) for k, c in census.items() if k[0] == ph]
        if not rows:
            continue
        ns = max(state["steps"].get(ph, 1), 1)
        print("\n  ---- %s (%d forward steps; counts are per step)" % (ph, ns), flush=True)
        print("  %-30s %-34s %-26s -> %-20s %7s" % ("module", "op", "in dtypes", "out dtypes", "n/step"))
        for (p_, where, op, i, o), c in sorted(rows, key=lambda x: (x[0][1], x[0][2])):
            flag = " <-- fp32" if ("float32" in i or "float32" in o) else ""
            print("  %-30s %-34s %-26s -> %-20s %7.1f%s" % (where[:30], op[:34], ",".join(i)[:26], ",".join(o)[:20],
                                                           c / ns, flag), flush=True)
        f32 = sum(c for (p_, w, op, i, o), c in rows if "float32" in i or "float32" in o)
        print("  ops touching fp32: %.0f of %.0f per step" % (f32 / ns, sum(c for _, c in rows) / ns), flush=True)

    print("\n==== D. SOURCE LINES THAT FORCE FP32 (kernels / module code)", flush=True)
    import vllm
    base = os.path.dirname(vllm.__file__)
    model_files = subprocess.run(["grep", "-rl", "--include=*.py", "EkaV1", base], capture_output=True,
                                 text=True).stdout.split()
    files = model_files + [os.path.join(base, f) for f in (
        "model_executor/layers/mamba/mamba_mixer2.py", "model_executor/layers/mamba/ops/mamba_ssm.py",
        "model_executor/layers/mamba/ops/ssd_combined.py", "model_executor/layers/mamba/ops/ssd_chunk_scan.py",
        "model_executor/layers/mamba/ops/ssd_state_passing.py", "model_executor/layers/mamba/ops/causal_conv1d.py",
        "model_executor/layers/mamba/mamba_utils.py", "model_executor/layers/fused_moe/fused_moe.py",
        "model_executor/layers/fused_moe/layer.py", "model_executor/layers/layernorm.py",
        "model_executor/layers/logits_processor.py", "v1/sample/sampler.py", "v1/sample/ops/topk_topp_sampler.py",
        "model_executor/layers/rotary_embedding/base.py", "model_executor/layers/mla.py")]
    rx = re.compile(r"float32|\.float\(\)|fp32|mamba_ssm_cache_dtype|mamba_cache_dtype")
    for f in files:
        if not os.path.exists(f):
            print("  (missing %s)" % f.replace(base, "vllm"))
            continue
        hits = [(i + 1, l.rstrip()) for i, l in enumerate(open(f)) if rx.search(l)]
        print("  == %s (%d lines)" % (f.replace(base, "vllm"), len(hits)), flush=True)
        for i, l in hits[:40]:
            print("    %5d: %s" % (i, l.strip()[:160]), flush=True)


@app.function(image=image, volumes={"/vol": VOL}, timeout=1800)
def kernel_dtypes():
    import glob
    import sqlite3
    from collections import defaultdict
    VOL.reload()
    for sq in sorted(glob.glob("/vol/out/prof_b100/*.sqlite")):
        con = sqlite3.connect(sq)
        names = dict(con.execute("select id, value from StringIds"))
        agg = defaultdict(lambda: [0.0, 0])
        for s, e, sn, dn in con.execute("select start, end, shortName, demangledName from CUPTI_ACTIVITY_KIND_KERNEL"):
            full = names.get(dn, names.get(sn, "?"))
            low = full.lower()
            tags = []
            if re.search(r"bfloat16|bf16", low):
                tags.append("bf16")
            if re.search(r"(?<![a-z_])float(?![a-z_0-9])|fp32|f32", low):
                tags.append("fp32")
            if re.search(r"(?<![a-z_])half|fp16|f16", low):
                tags.append("fp16")
            if re.search(r"fp8|e4m3|e5m2", low):
                tags.append("fp8")
            key = ("+".join(tags) or ("no dtype in name (triton/other)")), names.get(sn, "?")
            agg[key][0] += (e - s) / 1e6
            agg[key][1] += 1
        tot = sum(v[0] for v in agg.values())
        print("\n==== %s  (kernel time %.1f ms)" % (os.path.basename(sq), tot), flush=True)
        by = defaultdict(float)
        for (tag, _), (ms, _) in agg.items():
            by[tag] += ms
        for tag, ms in sorted(by.items(), key=lambda x: -x[1]):
            print("  %-36s %6.1f%%" % (tag, 100 * ms / tot))
        for (tag, k), (ms, c) in sorted(agg.items(), key=lambda x: -x[1][0])[:40]:
            print("    %6.1f%%  %-12s %s" % (100 * ms / tot, tag, k[:110]), flush=True)


@app.local_entrypoint()
def main():
    audit.remote()


@app.local_entrypoint()
def kernels():
    kernel_dtypes.remote()
