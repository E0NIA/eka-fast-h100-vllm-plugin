"""eka_plugin_test.py -- installs the eka_vllm_fast plugin (pip, prebuilt CUDA extension) on top of vLLM 0.31.0 + Soket's
hotpatch and A/Bs it through plain `vllm serve` (P0: plugin installed, no config = stock path; P1: eka_fast).
Derived from eka_fuse_ab.py: A/B of the batch-100 BF16 fusions, all variants in ONE H100 container (same card, same load).

Variants (vLLM 0.31.0 + Soket patch; fused model file = scripts/eka_fused/eka_v1.py, flags read at import):
  V0 base       stock model file
  V1 fuse       EKA_FUSE_MOE=1  (merged in/out matmuls, fused top-k, direct experts call; FP32 router matmul)
  V2 fuse+bf16  EKA_FUSE_MOE=1 EKA_BF16_ROUTER=1 (router rows inside the merged BF16 matmul)
  V3 V2+FlashMLA  --attention-backend FLASHMLA
Per variant:
  * agreement: 32 SPEED-Bench prompts, greedy (temperature 0), 200 tokens, sent together; texts compared with V0
  * speed: `vllm bench serve` SPEED-Bench throughput_1k, 100 requests at t=0, 3,072 tokens each, --ignore-eos;
    TPOT and aggregate tok/s per 1K stretch
Run from this folder:   modal run eka_fuse_ab.py::main      (~30 min of one H100)
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"
HERE = os.path.dirname(os.path.abspath(__file__))
GEN = 3072
N = 100
SUBSET = "throughput_1k"
OUT = "/vol/out/plugin_test"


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
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda"})
         .add_local_dir(os.path.join(os.path.dirname(HERE), "eka_vllm_fast"), "/root/eka_vllm_fast", copy=True,
                        ignore=["**/__pycache__", "**/build", "**/*.egg-info"])
         .run_commands("cd /root/eka_vllm_fast && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0a pip install --no-build-isolation . && cd / "
                       "&& python -c 'import torch, eka_vllm_fast._C as c; print(\"prebuilt ext:\", c.__file__)'"))
app = modal.App("eka1-plugin-test")

VARIANTS = [
    ("P0_plugin_off", {}, [], False),
    ("P1_plugin_eka_fast", {}, ["--additional-config", '{"eka_fast": true}'], False),
    ("V0_base", {}, [], False),
    ("V4_fuse_df11_mt1", {"EKA_FUSE_MOE": "1", "EKA_DF11": "1", "EKA_DF11_MT": "1"}, [], True),
    ("V1_fuse", {"EKA_FUSE_MOE": "1"}, [], True),
    ("V5_fuse_df11_mt2", {"EKA_FUSE_MOE": "1", "EKA_DF11": "1", "EKA_DF11_MT": "2"}, [], True),
    ("V2_fuse_bf16router", {"EKA_FUSE_MOE": "1", "EKA_BF16_ROUTER": "1"}, [], True),
    ("V6_fuse_bf16_df11", {"EKA_FUSE_MOE": "1", "EKA_BF16_ROUTER": "1", "EKA_DF11": "1"}, [], True),
    ("V7_V6_small", {"EKA_FUSE_MOE": "1", "EKA_BF16_ROUTER": "1", "EKA_DF11": "1", "EKA_SMALL_FUSE": "1"}, [], True),
]
if os.environ.get("AB_VARIANTS"):
    VARIANTS = [v for v in VARIANTS if v[0] in os.environ["AB_VARIANTS"].split(",")]


def write_jsonl(subset, out_dir):
    import pyarrow.parquet as pq
    rows = pq.read_table("/vol/inputs/speedbench/%s.parquet" % subset).to_pylist()
    os.makedirs(out_dir, exist_ok=True)
    texts = []
    with open(os.path.join(out_dir, subset + ".jsonl"), "w") as f:
        for r in rows:
            t = r["turns"][0] if isinstance(r["turns"], (list, tuple)) else r["turns"]
            if not t or "SHOULD BE FETCHED" in t:
                continue
            f.write(json.dumps({"category": r["category"], "messages": [{"role": "user", "content": t}]}) + "\n")
            texts.append(t)
    return texts


def start_server(env_extra, args_extra, log_path, name="x"):
    env = dict(os.environ)
    env.update(env_extra)
    env["VLLM_CACHE_ROOT"] = "/tmp/vcache_" + name          # no torch.compile cache sharing across variants
    env["TORCH_EXTENSIONS_DIR"] = "/tmp/torch_ext"
    log = open(log_path, "w")
    srv = subprocess.Popen(["vllm", "serve", "/vol/repo", "--trust-remote-code", "--dtype", "bfloat16",
                            "--served-model-name", "eka", "--port", "8000", "--max-model-len", "12288",
                            "--max-num-seqs", "128", "--gpu-memory-utilization", "0.90", "--seed", "0"] + args_extra,
                           stdout=log, stderr=subprocess.STDOUT, env=env)
    import urllib.request
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            return srv, time.time() - t0
        except Exception:
            if srv.poll() is not None or time.time() - t0 > 2400:
                print(open(log_path).read()[-5000:], flush=True)
                try:
                    srv.kill()
                except Exception:
                    pass
                return None, time.time() - t0
            time.sleep(5)


def stop_server(srv):
    srv.terminate()
    try:
        srv.wait(timeout=120)
    except Exception:
        srv.kill()
        srv.wait()
    time.sleep(5)


def greedy_texts(prompts):
    import urllib.request
    out = [None] * len(prompts)

    def one(i):
        body = json.dumps({"model": "eka", "messages": [{"role": "user", "content": prompts[i]}],
                           "temperature": 0.0, "max_tokens": 200, "seed": 0}).encode()
        req = urllib.request.Request("http://127.0.0.1:8000/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            out[i] = json.loads(urllib.request.urlopen(req, timeout=600).read())["choices"][0]["message"]["content"]
        except Exception as e:
            out[i] = "ERROR %r" % e
    th = [threading.Thread(target=one, args=(i,)) for i in range(len(prompts))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


def post(path, body, timeout=900):
    import urllib.request
    req = urllib.request.Request("http://127.0.0.1:8000" + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def par(fn, n):
    out = [None] * n
    def one(i):
        try:
            out[i] = fn(i)
        except Exception as e:
            out[i] = e
    th = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


def gen_ids(prompt_ids, n_new=200):
    def one(i):
        r = post("/v1/completions", {"model": "eka", "prompt": prompt_ids[i], "max_tokens": n_new,
                                     "temperature": 0.0, "logprobs": 1, "return_tokens_as_token_ids": True})
        return [int(t.split(":")[-1]) for t in r["choices"][0]["logprobs"]["tokens"]]
    return par(one, len(prompt_ids))


def teacher_forced(prompt_ids, gens):
    """fraction of V0's generated tokens that are this server's top-1 when fed V0's exact sequence"""
    def one(i):
        P = len(prompt_ids[i])
        r = post("/v1/completions", {"model": "eka", "prompt": prompt_ids[i] + gens[i], "max_tokens": 1,
                                     "temperature": 0.0, "prompt_logprobs": 1})
        pl = r["choices"][0].get("prompt_logprobs") or r.get("prompt_logprobs")
        hit = tot = 0
        for j, tok in enumerate(gens[i]):
            d = pl[P + j]
            if not d:
                continue
            ent = d.get(str(tok))
            tot += 1
            hit += int(ent is not None and ent.get("rank") == 1)
        return hit, tot
    res = par(one, len(prompt_ids))
    ok = [x for x in res if isinstance(x, tuple)]
    errs = [x for x in res if not isinstance(x, tuple)]
    if errs:
        print("  teacher-forced errors: %d (first: %r)" % (len(errs), errs[0]), flush=True)
    h = sum(x[0] for x in ok)
    t = sum(x[1] for x in ok)
    return h / max(t, 1), t


def agreement(a, b):
    exact = sum(1 for x, y in zip(a, b) if x == y)
    pref = []
    for x, y in zip(a, b):
        n = 0
        for cx, cy in zip(x or "", y or ""):
            if cx != cy:
                break
            n += 1
        pref.append(n / max(1, max(len(x or ""), len(y or ""))))
    return exact, sum(pref) / len(pref)


def stretches(path):
    import numpy as np
    d = json.load(open(path))
    T = [tf + np.concatenate([[0.0], np.cumsum(it)]) for it, tf in zip(d["itls"], d["ttfts"])]
    top = min(len(t) for t in T)
    rows = []
    for a in range(0, top, 1024):
        b = min(a + 1024, top)
        s = np.array([t[a] for t in T])
        e = np.array([t[b - 1] for t in T])
        per = (e - s) / max(b - 1 - a, 1)
        agg = len(T) * (b - a) / (e.max() - s.min()) if a else len(T) * b / e.max()
        rows.append((a, b, 1000 * per.mean(), agg))
    return d, rows


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=131072)
def run(names=None, gen=None):
    global GEN, VARIANTS
    import vllm
    if gen:
        GEN = int(gen)
    if names:
        VARIANTS = [v for n in names.split(",") for v in VARIANTS if v[0] == n]
    print("GEN %d variants %s" % (GEN, [v[0] for v in VARIANTS]), flush=True)
    VOL.reload()
    os.makedirs(OUT, exist_ok=True)
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True,
                         text=True).stdout, flush=True)
    target = os.path.join(os.path.dirname(vllm.__file__), "model_executor", "models", "eka_v1.py")
    stock = "/tmp/eka_v1_stock.py"
    shutil.copy(target, stock)
    texts = write_jsonl(SUBSET, "/tmp/speedbench")
    prompts = texts[:32]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)
    prompt_ids = []
    for p in prompts:
        r = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
        if hasattr(r, "keys"):
            r = r["input_ids"]
        prompt_ids.append([int(x) for x in r])
    print("prompt token lengths:", [len(p) for p in prompt_ids][:8], flush=True)
    results, ref, ref_gen = {}, None, None
    print(subprocess.run(["pip", "show", "eka-vllm-fast"], capture_output=True, text=True).stdout, flush=True)
    import vllm.config as _vc
    src_dir = os.path.dirname(_vc.__file__)
    print("additional_config in config hashing:", subprocess.run(
        ["grep", "-rn", "additional_config", src_dir], capture_output=True, text=True).stdout[:3000], flush=True)
    for name, env_extra, args_extra, fused_file in VARIANTS:
        shutil.copy("/root/eka_fused_v1.py" if fused_file else stock, target)
        print("\n" + "=" * 100 + "\n%s  env=%s args=%s file=%s" % (name, env_extra, args_extra,
                                                                    "fused" if fused_file else "stock"), flush=True)
        log_path = "/tmp/server_%s.log" % name
        srv, t_up = start_server(env_extra, args_extra, log_path, name)
        if srv is None:
            print("%s: SERVER FAILED to start (%.0f s)" % (name, t_up), flush=True)
            results[name] = {"failed": True}
            continue
        for line in open(log_path).read().splitlines():
            if any(k in line for k in ("EKA fusions", "EKA DF11", "eka_vllm_fast", "already registered", "overwritten",
                                       "attention backend", "KV cache memory", "GPU KV cache size", "plugin",
                                       "Error", "error")):
                print("  | " + line.strip()[-220:], flush=True)
        print("  server up in %.0f s" % t_up, flush=True)
        g = greedy_texts(prompts)
        if ref is None:
            ref = g
        ex, pf = agreement(ref, g)
        print("  greedy text vs V0: %d/%d identical, mean common prefix %.1f%%" % (ex, len(g), 100 * pf),
              flush=True)
        print("  sample: %r" % (g[0][:160],), flush=True)
        if ref_gen is None:
            ref_gen = gen_ids(prompt_ids)
            bad = [x for x in ref_gen if not isinstance(x, list)]
            if bad:
                print("  V0 token generation failed: %r" % bad[0], flush=True)
                ref_gen = None
        tf = (float("nan"), 0)
        if ref_gen is not None:
            tf = teacher_forced(prompt_ids, ref_gen)
        print("  TEACHER-FORCED top-1 agreement with V0's tokens: %.4f over %d positions" % tf, flush=True)
        res_name = "bench_%s.json" % name
        cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", "http://127.0.0.1:8000", "--model", "eka",
               "--tokenizer", "/vol/repo", "--trust-remote-code", "--dataset-name", "speed_bench",
               "--dataset-path", "/tmp/speedbench", "--speed-bench-dataset-subset", SUBSET,
               "--speed-bench-output-len", str(GEN), "--num-prompts", str(N), "--request-rate", "inf",
               "--ignore-eos", "--seed", "0", "--num-warmups", "2", "--percentile-metrics", "ttft,tpot,itl",
               "--save-result", "--save-detailed", "--result-dir", OUT, "--result-filename", res_name,
               "--disable-tqdm"]
        rc = subprocess.run(cmd, capture_output=True, text=True)
        if rc.returncode != 0:
            print("  bench failed:", rc.stdout[-2000:], rc.stderr[-2000:], flush=True)
            results[name] = {"failed": True, "agree_exact": ex, "agree_prefix": pf}
        else:
            d, rows = stretches(os.path.join(OUT, res_name))
            print("  output tok/s %.1f | mean TPOT %.2f ms | mean TTFT %.0f ms" % (
                d["output_throughput"], d["mean_tpot_ms"], d["mean_ttft_ms"]), flush=True)
            for a, b, tp, agg in rows:
                print("    %5d-%-5d  TPOT %.2f ms  aggregate %.0f tok/s" % (a, b, tp, agg), flush=True)
            results[name] = dict(tok_s=d["output_throughput"], tpot=d["mean_tpot_ms"], ttft=d["mean_ttft_ms"],
                                 stretches=rows, agree_exact=ex, agree_prefix=pf, tf=tf[0])
        if name == "P1_plugin_eka_fast" and not results[name].get("failed"):
            rnd_name = "bench_random_%s.json" % name
            rnd_cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", "http://127.0.0.1:8000",
                       "--model", "eka", "--tokenizer", "/vol/repo", "--trust-remote-code",
                       "--dataset-name", "random", "--random-input-len", "1024",
                       "--random-output-len", str(GEN), "--num-prompts", str(N), "--request-rate", "inf",
                       "--ignore-eos", "--seed", "42", "--num-warmups", "2", "--percentile-metrics", "ttft,tpot,itl",
                       "--save-result", "--save-detailed", "--result-dir", OUT, "--result-filename", rnd_name,
                       "--disable-tqdm"]
            rc_r = subprocess.run(rnd_cmd, capture_output=True, text=True)
            if rc_r.returncode != 0:
                print("  random bench failed:", rc_r.stdout[-2000:], rc_r.stderr[-2000:], flush=True)
                results[name + "_random"] = {"failed": True}
            else:
                dr, rows_r = stretches(os.path.join(OUT, rnd_name))
                print("  [random 1K->%d] output tok/s %.1f | mean TPOT %.2f ms | mean TTFT %.0f ms" % (
                    GEN, dr["output_throughput"], dr["mean_tpot_ms"], dr["mean_ttft_ms"]), flush=True)
                for a, b, tp, agg in rows_r:
                    print("    %5d-%-5d  TPOT %.2f ms  aggregate %.0f tok/s" % (a, b, tp, agg), flush=True)
                results[name + "_random"] = dict(tok_s=dr["output_throughput"], tpot=dr["mean_tpot_ms"],
                                                 ttft=dr["mean_ttft_ms"], stretches=rows_r, agree_exact=ex,
                                                 agree_prefix=pf, tf=tf[0])
        for line in open(log_path).read().splitlines():
            if "Traceback" in line or "ERROR" in line:
                print("  | " + line.strip()[-220:], flush=True)
        stop_server(srv)
        VOL.commit()
    shutil.copy(stock, target)
    print("\n" + "=" * 100 + "\nSUMMARY (same container)", flush=True)
    base = results.get("V0_base", {}).get("tpot") or results.get("P0_plugin_off", {}).get("tpot")
    for name, r in results.items():
        if r.get("failed"):
            print("  %-22s FAILED" % name)
            continue
        print("  %-22s %7.1f tok/s | TPOT %.2f ms (%s) | teacher-forced top-1 %.4f | greedy identical %d/32" % (
            name, r["tok_s"], r["tpot"], "%+.1f%% vs V0" % (100 * (base / r["tpot"] - 1)) if base else "-",
            r.get("tf", float("nan")), r["agree_exact"]), flush=True)
    json.dump(results, open(OUT + "/summary.json", "w"), indent=1)
    VOL.commit()


@app.local_entrypoint()
def main(names: str = "", gen: int = 0):
    run.remote(names or None, gen or None)

@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def unit():
    """Losslessness + kernel check of the installed plugin on real expert weights (layers 1, 27, 51)."""
    import glob
    import re
    import torch
    from safetensors import safe_open
    from eka_vllm_fast import df11
    VOL.reload()
    ext = df11.ext()
    print("extension:", ext.__file__ if hasattr(ext, "__file__") else ext, flush=True)
    where = {}
    for f in sorted(glob.glob("/vol/repo/*.safetensors")):
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                where[k] = f

    def load(k):
        with safe_open(where[k], framework="pt", device="cuda") as sf:
            return sf.get_tensor(k)
    torch.manual_seed(0)
    for L in (1, 27, 51):
        rx = re.compile(r"^model\.decoder\.layers\.%d\.mlp\.experts\.(\d+)\.(.+)\.weight$" % L)
        pr = {}
        for k in where:
            m = rx.match(k)
            if m:
                pr.setdefault(m.group(2), {})[int(m.group(1))] = k
        if not pr:
            continue
        E = len(pr["linear_fc2"])
        w13 = torch.stack([torch.cat([load(pr["linear_fc1.gate_proj"][i]), load(pr["linear_fc1.up_proj"][i])], 0)
                           for i in range(E)]).contiguous()
        w2 = torch.stack([load(pr["linear_fc2"][i]) for i in range(E)]).contiguous()
        for label, W, inter in (("w13", w13, 0), ("w2", w2, 0), ("w13-interleaved", w13, 1)):
            Ee, N, K = W.shape
            Wp = W.view(Ee, 2, N // 2, K).transpose(1, 2).reshape(Ee, N, K) if inter else W
            sm, off, base, esc = df11.encode(Wp)
            U = torch.empty_like(W)
            ext.df11_unpack(sm, off, base, U, Ee, N, K, inter, esc["ptr"], esc["k"], esc["val"])
            z = torch.empty(0, dtype=torch.int32, device="cuda")
            U0 = torch.empty_like(W)
            ext.df11_unpack(sm, off, base, U0, Ee, N, K, inter, z, z.to(torch.int16), z.to(torch.bfloat16))
            torch.cuda.synchronize()
            exact = torch.equal(U.view(torch.int16), W.view(torch.int16))
            nbad0 = int((U0.view(torch.int16) != W.view(torch.int16)).sum())
            print("layer %2d %-16s escapes %7d (%.4f%%) | unpack == original bit-exact: %s | without escape list: "
                  "%d weights differ" % (L, label, esc["n"], 100 * esc["n"] / W.numel(), exact, nbad0), flush=True)
            if inter:
                from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
                M, topk = 100, 6
                x = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
                ids = torch.stack([torch.randperm(Ee, device="cuda")[:topk] for _ in range(M)]).to(torch.int32)
                sids, eids, ntpp = moe_align_block_size(ids, 16, Ee, None, ignore_invalid_experts=True)
                nv = M * topk
                if sids.numel() % 16:
                    sids = torch.cat([sids, sids.new_full((16 - sids.numel() % 16,), nv)])
                tw = torch.rand(nv, device="cuda", dtype=torch.float32) * 0.5
                Ca = torch.empty(nv, N // 2, dtype=torch.bfloat16, device="cuda")
                ext.moe_df11_mm_act(x, topk, sids, eids, ntpp, nv, sm, off, base, Ca, N, K, tw,
                                    esc["ptr"], esc["k"], esc["val"], esc["clamp"])
                g_u = torch.bmm(x[:, None, :].expand(M, topk, K).reshape(nv, 1, K),
                                W[ids.long()].reshape(nv, N, K).transpose(1, 2)).reshape(nv, N)
                gf, uf = g_u[:, :N // 2].float(), g_u[:, N // 2:].float()
                ref_act = ((torch.nn.functional.silu(gf).to(torch.bfloat16).float() *
                            uf.to(torch.bfloat16).float()).to(torch.bfloat16).float() * tw[:, None]).to(torch.bfloat16)
                torch.cuda.synchronize()
                print("    moe_df11_mm_act eq cuBLAS+SiLU: %.4f%% | max_err: %.3e" % (
                    100 * float((Ca == ref_act).float().mean()), float((Ca.float() - ref_act.float()).abs().max())), flush=True)
                continue
            # routed matmul vs cuBLAS on the exact weights: M=100 tokens, top-6 random experts
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
            M, topk = 100, 6
            x = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
            ids = torch.stack([torch.randperm(Ee, device="cuda")[:topk] for _ in range(M)]).to(torch.int32)
            sids, eids, ntpp = moe_align_block_size(ids, 16, Ee, None, ignore_invalid_experts=True)
            nv = M * topk
            rem = sids.numel() % 16
            if rem:
                sids = torch.cat([sids, sids.new_full((16 - rem,), nv)])
            outs = {}
            for tag, ee in (("exact", esc), ("no_escapes", dict(ptr=z, k=z.to(torch.int16), val=z.to(torch.bfloat16),
                                                                   clamp=z.to(torch.bfloat16)))):
                C = torch.zeros(nv, N, dtype=torch.bfloat16, device="cuda")
                ext.moe_df11_mm(x, topk, sids, eids, ntpp, nv, sm, off, base, C, N, K, 1, 8, ee["ptr"], ee["k"],
                                ee["val"], ee["clamp"])
                outs[tag] = C
            ref32 = torch.einsum("mk,mjnk->mjn", x.float(), W[ids.long()].float()).reshape(nv, N)
            refbf = torch.bmm(x[:, None, :].expand(M, topk, K).reshape(nv, 1, K),
                              W[ids.long()].reshape(nv, N, K).transpose(1, 2)).reshape(nv, N)
            for tag, C in outs.items():
                d32 = float((C.float() - ref32).abs().max())
                same = float((C == refbf).float().mean())
                print("    %-11s max |C - fp32 ref| %.3e | identical to cuBLAS bf16: %.4f%%" % (tag, d32, 100 * same),
                      flush=True)
            print("    cuBLAS     max |C - fp32 ref| %.3e" % float((refbf.float() - ref32).abs().max()), flush=True)

    # embed_tokens DF11 + TMA-BF16 + dense DF11 lossless unpack & matmul checks
    emb = load("model.embedding.word_embeddings.weight").contiguous()
    esm, eoff, eb, eesc = df11.encode_rows(emb)
    eU = torch.empty_like(emb)
    ext.rows_df11_unpack(esm, eoff, eb, eU, eesc["ptr"], eesc["k"], eesc["val"], emb.shape[1])
    tids64 = torch.randint(0, emb.shape[0], (100,), device="cuda", dtype=torch.int64)
    tids32 = tids64.to(torch.int32)
    g64 = ext.embed_df11_gather(tids64, esm, eoff, eb, eesc["ptr"], eesc["k"], eesc["val"], emb.shape[1])
    g32 = ext.embed_df11_gather(tids32, esm, eoff, eb, eesc["ptr"], eesc["k"], eesc["val"], emb.shape[1])
    ref_e = torch.nn.functional.embedding(tids64, emb)
    torch.cuda.synchronize()
    print("embed_tokens [%d, %d] esc=%d | unpack bit-exact=%s | gather64 bit-exact=%s | gather32 bit-exact=%s" % (
        emb.shape[0], emb.shape[1], eesc["n"], torch.equal(eU, emb),
        torch.equal(g64, ref_e), torch.equal(g32, ref_e)), flush=True)
    del emb, esm, eoff, eb, eU

    ws = torch.empty(12 * 128 * 10304, dtype=torch.float32, device="cuda")
    m_out = load("model.decoder.layers.0.mixer.out_proj.weight").contiguous()
    xd = (torch.randn(100, m_out.shape[1], device="cuda") * 0.5).to(torch.bfloat16)
    xp = (torch.randn(600, m_out.shape[1], device="cuda") * 0.5).to(torch.bfloat16)
    tb = ext.make_tmap(m_out, 128)
    cb_d = torch.nn.functional.linear(xd, m_out)
    cb_p = torch.nn.functional.linear(xp, m_out)
    tma_d = ext.wgmma_tma_bf16_mm(xd, m_out, tb, ws, m_out.shape[0], m_out.shape[1], 2, 4, 6)
    tma_p = ext.wgmma_tma_bf16_mm(xp, m_out, tb, ws, m_out.shape[0], m_out.shape[1], 2, 4, 6)
    torch.cuda.synchronize()
    print("mamba_out TMA-BF16 decode eq=%.2f%% prefill eq=%.2f%%" % (
        100 * float((tma_d == cb_d).float().mean()), 100 * float((tma_p == cb_p).float().mean())), flush=True)


@app.local_entrypoint()
def unit_main():
    unit.remote()
