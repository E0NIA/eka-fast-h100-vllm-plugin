"""eka_fuse_ab.py -- A/B of the batch-100 BF16 fusions, all variants in ONE H100 container (same card, same load).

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
OUT = "/vol/out/fuse_ab"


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
         .add_local_file(os.path.join(HERE, "eka_fused", "eka_v1.py"), "/root/eka_fused_v1.py")
         .add_local_file(os.path.join(HERE, "eka_fused", "eka_df11_kernels.py"), "/root/eka_df11_kernels.py"))
app = modal.App("eka1-fuse-ab")

VARIANTS = [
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
    df11_src = "/root/eka_df11_kernels.py"
    shutil.copy(df11_src, os.path.join(os.path.dirname(target), "eka_df11_kernels.py"))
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
            if any(k in line for k in ("EKA fusions", "EKA DF11", "attention backend", "KV cache memory",
                                       "GPU KV cache size", "Error", "error")):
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
        for line in open(log_path).read().splitlines():
            if "Traceback" in line or "ERROR" in line:
                print("  | " + line.strip()[-220:], flush=True)
        stop_server(srv)
        VOL.commit()
    shutil.copy(stock, target)
    print("\n" + "=" * 100 + "\nSUMMARY (same container)", flush=True)
    base = results.get("V0_base", {}).get("tpot")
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
