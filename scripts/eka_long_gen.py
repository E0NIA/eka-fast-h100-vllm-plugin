"""eka_long_gen.py -- EKA-1 BF16 baseline with vLLM's official serving benchmark, Soket's setup (100 requests sent at
once, one H100), with every request generating 10,240 tokens, so the SAME requests are timed as their generations
grow from 1K to 10K tokens.

Server: `vllm serve` (vLLM 0.31.0 + EKA's official patch, BF16, CUDA graphs, no MTP = the baseline).
Client: `vllm bench serve --dataset-name speed_bench --speed-bench-dataset-subset throughput_1k` (vLLM's built-in
SPEED-Bench loader; prompts ~1K tokens, chat template applied), --num-prompts 100, --request-rate inf (all at t=0),
--speed-bench-output-len 10240, --ignore-eos, sampling left at the benchmark's default, --save-detailed.
vLLM's loader reads <dir>/<subset>.jsonl with a `messages` column; it is written here from the SPEED-Bench parquet
already on the volume (placeholder rows that need NVIDIA's fetch script are skipped).
Reported (from the per-request inter-token latencies the benchmark saves):
  * whole run: vLLM's own summary (output throughput, TTFT, TPOT, ITL)
  * per 1K-token stretch of generation: mean TPOT over requests and aggregate output tok/s in that stretch
  * 10 s wall-clock windows: tok/s, requests still decoding, mean position
Run from this folder:   modal run eka_long_gen.py          (~15-20 min of one H100)
CPU-only probes:        modal run eka_long_gen.py::help_probe   /   modal run eka_long_gen.py::src_probe
"""
import os
import subprocess
import sys

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
GEN = 10240
N = 100
SUBSET = "throughput_1k"
RESULT = "/vol/out/eka_vllmbench_%s_gen%d.json" % (SUBSET, GEN)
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
         .pip_install("pandas", "datasets")          # vllm[bench] extras, needed by `vllm bench serve`
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda"}))
app = modal.App("eka1-long-gen")


def write_jsonl(subset, out_dir):
    import json
    import pyarrow.parquet as pq
    rows = pq.read_table("/vol/inputs/speedbench/%s.parquet" % subset).to_pylist()
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    with open(os.path.join(out_dir, subset + ".jsonl"), "w") as f:
        for r in rows:
            t = r["turns"][0] if isinstance(r["turns"], (list, tuple)) else r["turns"]
            if not t or "SHOULD BE FETCHED" in t:
                continue
            f.write(json.dumps({"category": r["category"], "messages": [{"role": "user", "content": t}]}) + "\n")
            n += 1
    return n, len(rows)


def analyze(path, gen):
    import json
    import numpy as np
    d = json.load(open(path))
    keys = [k for k in d if isinstance(d[k], (int, float))]
    print("\nvLLM bench summary:", flush=True)
    for k in sorted(keys):
        print("  %-28s %s" % (k, d[k]), flush=True)
    itls, ttfts, outl = d.get("itls"), d.get("ttfts"), d.get("output_lens")
    if not itls:
        print("no per-request itls in the result (keys: %s)" % sorted(d)[:40], flush=True)
        return
    T = []
    for it, tf in zip(itls, ttfts):
        T.append(tf + np.concatenate([[0.0], np.cumsum(it)]))      # arrival time of every token, request sent at t=0
    n = [len(t) for t in T]
    print("\nrequests %d | tokens per request min %d max %d | ITL entries ~= output tokens - 1 (multi-token chunks "
          "count once)" % (len(T), min(n), max(n)), flush=True)
    K = 1024
    print("\nBY GENERATION STRETCH (every request passes through every stretch; TPOT = mean over requests):")
    print("  %-12s | %8s | %8s | %15s" % ("tokens", "TPOT ms", "p90 ms", "aggregate tok/s"))
    rows = []
    top = min(n)
    for a in range(0, top, K):
        b = min(a + K, top)
        s = np.array([t[a] for t in T])
        e = np.array([t[b - 1] for t in T])
        per = (e - s) / max(b - 1 - a, 1)
        agg = len(T) * (b - a) / (e.max() - s.min()) if a else len(T) * b / e.max()
        rows.append(dict(a=a, b=b, tpot=float(1000 * per.mean()), p90=float(1000 * np.percentile(per, 90)),
                         agg=float(agg)))
        print("  %5d-%-6d | %8.2f | %8.2f | %15.0f" % (a, b, 1000 * per.mean(), 1000 * np.percentile(per, 90), agg),
              flush=True)
    wall = max(t[-1] for t in T)
    print("\nWALL-CLOCK WINDOWS (10 s):")
    allt = np.sort(np.concatenate(T))
    edges = np.arange(0, wall + 10, 10)
    cnt, _ = np.histogram(allt, edges)
    for i in range(len(cnt)):
        mid = edges[i] + 5
        active = sum(1 for t in T if t[0] <= mid <= t[-1])
        pos = np.mean([np.searchsorted(t, mid) for t in T])
        print("  %5.0f-%-5.0f s | %6.0f tok/s | decoding %3d | mean position %6.0f" % (
            edges[i], edges[i + 1], cnt[i] / 10, active, pos), flush=True)
    json.dump(dict(stretch=rows, wall=float(wall)), open(path.replace(".json", "_stretch.json"), "w"))


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def run():
    import time
    import urllib.request
    VOL.reload()
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.memory", "--format=csv"],
                         capture_output=True, text=True).stdout, flush=True)
    kept, tot = write_jsonl(SUBSET, "/tmp/speedbench")
    print("SPEED-Bench %s: %d of %d rows usable (placeholders skipped)" % (SUBSET, kept, tot), flush=True)
    log = open("/tmp/server.log", "w")
    srv = subprocess.Popen(["vllm", "serve", "/vol/repo", "--trust-remote-code", "--dtype", "bfloat16",
                            "--served-model-name", "eka", "--port", "8000", "--max-model-len", "12288",
                            "--max-num-seqs", "128", "--gpu-memory-utilization", "0.90", "--seed", "0"],
                           stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            break
        except Exception:
            if srv.poll() is not None or time.time() - t0 > 1800:
                print(open("/tmp/server.log").read()[-6000:], flush=True)
                raise SystemExit("server failed")
            time.sleep(5)
    for line in open("/tmp/server.log").read().splitlines():
        if any(k in line for k in ("KV cache", "Maximum concurrency", "Model loading took")):
            print("  server: " + line.strip()[-200:], flush=True)
    print("server ready in %.0f s" % (time.time() - t0), flush=True)
    os.makedirs("/vol/out", exist_ok=True)
    cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", "http://127.0.0.1:8000", "--model", "eka",
           "--tokenizer", "/vol/repo", "--trust-remote-code", "--dataset-name", "speed_bench",
           "--dataset-path", "/tmp/speedbench", "--speed-bench-dataset-subset", SUBSET,
           "--speed-bench-output-len", str(GEN), "--num-prompts", str(N), "--request-rate", "inf", "--ignore-eos",
           "--seed", "0", "--num-warmups", "2", "--percentile-metrics", "ttft,tpot,itl,e2el",
           "--metric-percentiles", "50,90,99", "--save-result", "--save-detailed", "--result-dir", "/vol/out",
           "--result-filename", os.path.basename(RESULT), "--disable-tqdm"]
    print(" ".join(cmd), flush=True)
    rc = subprocess.run(cmd)
    for line in open("/tmp/server.log").read().splitlines():
        if "preempt" in line.lower():
            print("  server: " + line.strip()[-220:], flush=True)
    srv.terminate()
    VOL.commit()
    assert rc.returncode == 0, rc.returncode
    analyze(RESULT, GEN)
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()


@app.function(image=image, timeout=900)
def bench_help():
    """CPU-only: print `vllm bench serve --help=all` (dataset names and flags in this vLLM build)."""
    print(subprocess.run(["vllm", "bench", "serve", "--help=all"], capture_output=True, text=True).stdout, flush=True)


@app.function(image=image, timeout=900, volumes={"/vol": VOL})
def bench_src():
    """CPU-only: print vLLM's SPEED-Bench dataset loader source and what SPEED-Bench files the volume holds."""
    import vllm
    base = os.path.dirname(vllm.__file__)
    hits = subprocess.run(["grep", "-rl", "--include=*.py", "-i", "speed_bench\\|SpeedBench", base],
                          capture_output=True, text=True).stdout.split()
    print("files:", hits, flush=True)
    for f in hits:
        src = open(f).read()
        i = src.find("class SpeedBench")
        if i != -1:
            print("==== %s" % f)
            print(src[i:i + 7000], flush=True)
    for root, _, files in os.walk("/vol/inputs/speedbench"):
        print(root, files)


@app.local_entrypoint()
def help_probe():
    bench_help.remote()


@app.local_entrypoint()
def src_probe():
    bench_src.remote()
