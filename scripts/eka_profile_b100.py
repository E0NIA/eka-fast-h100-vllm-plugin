"""eka_profile_b100.py -- profile the EKA-1 BF16 vLLM baseline at batch 100 (same server flags and same
`vllm bench serve` SPEED-Bench throughput_1k load as eka_long_gen.py: 100 requests at t=0, 10,240 tokens each).

What one H100 container does, in order:
  1. bandwidth probe (separate process, before the server): copy and read-only GB/s = the real roofline of THIS card
  2. model config dump (sizes needed for byte accounting)
  3. `vllm serve` started under `nsys launch` (CUDA trace, CUDA-graph NODE level so graph kernels are visible)
  4. full startup log printed (MoE config, CUDA-graph mode, attention/Mamba backends, chunk size, cache dtypes)
  5. bench load; /metrics polled every 0.5 s (running / waiting / KV use / preemptions / generated tokens)
  6. three 2 s nsys captures when the mean generated position passes ~1K, ~5K, ~9.5K
  7. per capture: per-kernel table, category totals in ms/step, GPU busy vs idle gaps
Run from this folder:   modal run eka_profile_b100.py::main      (~20-25 min of one H100)
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
GEN = 10240
N = 100
SUBSET = "throughput_1k"
OUT = "/vol/out/prof_b100"
TRIGGERS = [1000, 5000, 9500]
CAPTURE_S = 2.0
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
         .apt_install("cuda-nsight-systems-12-9")
         .env({"HF_XET_HIGH_PERFORMANCE": "1", "HF_HOME": "/vol/hf", "EKA_PRINT_ARCH": "0",
               "VLLM_USE_FLASHINFER_SAMPLER": "0", "CUDA_HOME": "/usr/local/cuda"})
         .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eka_fused", "eka_v1.py"),
                         "/root/eka_fused_v1.py")
         .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eka_fused", "eka_df11_kernels.py"),
                         "/root/eka_df11_kernels.py"))
app = modal.App("eka1-profile-b100")

BW_PROBE = '''
import torch, time
n = 4 * 1024**3 // 2
x = torch.randn(n, device="cuda", dtype=torch.bfloat16); y = torch.empty_like(x)
def t(f, it=20):
    for _ in range(3): f()
    torch.cuda.synchronize(); s = time.perf_counter()
    for _ in range(it): f()
    torch.cuda.synchronize(); return (time.perf_counter() - s) / it
c = t(lambda: y.copy_(x)); r = t(lambda: x.sum(dtype=torch.float32))
print("BW copy %.0f GB/s (read+write) | read-only sum %.0f GB/s | %s" % (2 * x.numel() * 2 / c / 1e9,
      x.numel() * 2 / r / 1e9, torch.cuda.get_device_name()))
'''


def write_jsonl(subset, out_dir):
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


METRICS = ["vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
           "vllm:num_preemptions_total", "vllm:generation_tokens_total", "vllm:prompt_tokens_total"]


def scrape():
    import urllib.request
    txt = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5).read().decode()
    out = {}
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        for m in METRICS:
            if line.startswith(m + "{") or line.startswith(m + " "):
                try:
                    out[m] = out.get(m, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


CATS = [("moe_route", r"topk|align_block|moe_sum|grouped_topk|count_and_sort|router"),
        ("moe_experts", r"fused_moe|moe_kernel|moe_gemm|cutlass_moe|grouped_gemm"),
        ("mamba", r"selective|ssd|mamba|causal_conv|chunk_scan|chunk_state|state_passing|bmm_chunk|chunk_cumsum|"
                  r"conv1d|gated_rms"),
        ("attention", r"flash|mla|attn|attention|paged|merge_attn|concat_and_cache|reshape_and_cache"),
        ("sampler", r"sampl|argmax|softmax|sort|top_p|topp|logit|penalt|gumbel|exponential|multinomial"),
        ("dense_gemm", r"gemm|gemv|cutlass|xmma|nvjet|cublas|sm90_|ampere_|sm80_|splitk|matmul"),
        ("elementwise_norm", r"triton_|rms|norm|silu|act_and_mul|elementwise|vectorized|reduce|cat|copy|fill|"
                             r"index|gather|scatter|embedding|add")]


def cat_of(name):
    s = name.lower()
    for c, rx in CATS:
        if re.search(rx, s):
            return c
    return "other"


def analyze_capture(sqlite_path, label, step_ms):
    import sqlite3
    con = sqlite3.connect(sqlite_path)
    names = dict(con.execute("select id, value from StringIds"))
    rows = con.execute("select start, end, shortName, demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
                       "order by start").fetchall()
    if not rows:
        print("  [%s] no kernels captured" % label, flush=True)
        return None
    span = (rows[-1][1] - rows[0][0]) / 1e6
    busy, cur_s, cur_e = 0.0, rows[0][0], rows[0][1]
    for s, e, _, _ in rows[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy = (busy + cur_e - cur_s) / 1e6
    per = {}
    for s, e, sn, dn in rows:
        k = names.get(sn, str(sn))
        full = names.get(dn, k)
        d = per.setdefault(k, [0.0, 0, full])
        d[0] += (e - s) / 1e6
        d[1] += 1
    mem = 0.0
    for tbl in ("CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_MEMSET"):
        try:
            mem += sum((e - s) for s, e in con.execute("select start, end from %s" % tbl)) / 1e6
        except Exception:
            pass
    tot = sum(v[0] for v in per.values())
    steps = span / max(step_ms, 1e-9)          # decode steps inside the traced span, from the metrics-measured step time
    cnts = {}
    for v in per.values():
        cnts[v[1]] = cnts.get(v[1], 0) + 1
    print("  [%s] most common per-kernel launch counts (count: n kernels) %s" % (
        label, sorted(cnts.items(), key=lambda x: -x[1])[:12]), flush=True)
    print("\n==== CAPTURE %s | kernels %d | span %.1f ms | GPU busy %.1f ms (%.1f%%) | idle %.1f ms | memcpy/set %.2f "
          "ms | decode steps in window ~%.1f -> %.2f ms/step wall, %.2f ms/step kernels, %.2f ms/step idle"
          % (label, len(rows), span, busy, 100 * busy / span, span - busy, mem, steps, span / steps, tot / steps,
             (span - busy) / steps), flush=True)
    cats = {}
    for k, (ms, cnt, full) in per.items():
        c = cat_of(k + " " + full)
        cats.setdefault(c, [0.0, 0])
        cats[c][0] += ms
        cats[c][1] += cnt
    print("  %-18s %10s %8s %12s" % ("category", "ms/step", "%", "launch/step"))
    for c, (ms, cnt) in sorted(cats.items(), key=lambda x: -x[1][0]):
        print("  %-18s %10.3f %7.1f%% %12.1f" % (c, ms / steps, 100 * ms / tot, cnt / steps))
    print("  top kernels:")
    print("  %9s %7s %8s %9s  %-18s %s" % ("ms/step", "%", "n/step", "us/call", "category", "kernel"))
    for k, (ms, cnt, full) in sorted(per.items(), key=lambda x: -x[1][0])[:45]:
        print("  %9.3f %6.1f%% %8.1f %9.1f  %-18s %s" % (ms / steps, 100 * ms / tot, cnt / steps, 1000 * ms / cnt,
                                                       cat_of(k + " " + full), full[:150]), flush=True)
    return dict(label=label, span_ms=span, busy_ms=busy, steps=steps, cats={c: v[0] / steps for c, v in cats.items()},
                kernels={k: [v[0] / steps, v[1] / steps, v[2][:300]] for k, v in per.items()})


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def run(variant_env=None, extra_args=None, fused_file=False, out_dir=OUT):
    global OUT
    OUT = out_dir
    import vllm as _v
    if fused_file:
        shutil.copy("/root/eka_fused_v1.py", os.path.join(os.path.dirname(_v.__file__), "model_executor", "models",
                                                         "eka_v1.py"))
        shutil.copy("/root/eka_df11_kernels.py", os.path.join(os.path.dirname(_v.__file__), "model_executor",
                                                             "models", "eka_df11_kernels.py"))
    os.environ.update(variant_env or {})
    print("variant env %s args %s fused_file %s" % (variant_env, extra_args, fused_file), flush=True)
    import urllib.request
    VOL.reload()
    os.makedirs(OUT, exist_ok=True)
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,clocks.max.memory,clocks.max.sm,power.limit",
                          "--format=csv"], capture_output=True, text=True).stdout, flush=True)
    open("/tmp/bw.py", "w").write(BW_PROBE)
    print(subprocess.run([sys.executable, "/tmp/bw.py"], capture_output=True, text=True).stdout, flush=True)
    cfg = json.load(open("/vol/repo/config.json"))
    print("MODEL CONFIG:", json.dumps({k: v for k, v in cfg.items() if not isinstance(v, (dict, list)) or
                                       len(json.dumps(v)) < 400}, sort_keys=True), flush=True)
    kept, tot = write_jsonl(SUBSET, "/tmp/speedbench")
    print("SPEED-Bench %s: %d of %d rows usable" % (SUBSET, kept, tot), flush=True)

    nsys = shutil.which("nsys") or (sorted(glob.glob("/opt/nvidia/nsight-systems/*/bin/nsys")) or [None])[-1]
    print("nsys:", nsys, subprocess.run([nsys, "--version"], capture_output=True, text=True).stdout.strip()
          if nsys else "", flush=True)
    serve = ["vllm", "serve", "/vol/repo", "--trust-remote-code", "--dtype", "bfloat16", "--served-model-name", "eka",
             "--port", "8000", "--max-model-len", "12288", "--max-num-seqs", "128", "--gpu-memory-utilization", "0.90",
             "--seed", "0"] + list(extra_args or [])
    pre = [nsys, "launch", "--session-new=eka", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
           "--trace-fork-before-exec=true"] if nsys else []
    log = open("/tmp/server.log", "w")
    srv = subprocess.Popen(pre + serve, stdout=log, stderr=subprocess.STDOUT)
    use_nsys = bool(nsys)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=5)
            break
        except Exception:
            if srv.poll() is not None and use_nsys:
                print("server under nsys died; log tail:\n" + open("/tmp/server.log").read()[-4000:], flush=True)
                raise SystemExit("nsys launch failed")
            elif srv.poll() is not None or time.time() - t0 > 2400:
                print(open("/tmp/server.log").read()[-6000:], flush=True)
                raise SystemExit("server failed")
            time.sleep(5)
    print("server ready in %.0f s (nsys=%s)\n==== SERVER STARTUP LOG" % (time.time() - t0, use_nsys), flush=True)
    for line in open("/tmp/server.log").read().splitlines():
        print("  | " + line.rstrip()[:400], flush=True)
    startup_lines = len(open("/tmp/server.log").read().splitlines())

    cmd = ["vllm", "bench", "serve", "--backend", "vllm", "--base-url", "http://127.0.0.1:8000", "--model", "eka",
           "--tokenizer", "/vol/repo", "--trust-remote-code", "--dataset-name", "speed_bench",
           "--dataset-path", "/tmp/speedbench", "--speed-bench-dataset-subset", SUBSET,
           "--speed-bench-output-len", str(GEN), "--num-prompts", str(N), "--request-rate", "inf", "--ignore-eos",
           "--seed", "0", "--num-warmups", "2", "--percentile-metrics", "ttft,tpot,itl,e2el",
           "--metric-percentiles", "50,90,99", "--save-result", "--save-detailed", "--result-dir", OUT,
           "--result-filename", "bench.json", "--disable-tqdm"]
    bench = subprocess.Popen(cmd, stdout=open("/tmp/bench.log", "w"), stderr=subprocess.STDOUT)
    trace, captures = [], []
    base_gen, t_full, todo = None, None, list(TRIGGERS)
    last_print = 0.0
    while bench.poll() is None:
        try:
            m = scrape()
        except Exception as e:
            m = {"err": str(e)}
        now = time.time()
        m["t"] = now
        trace.append(m)
        run_n = m.get("vllm:num_requests_running", 0)
        gen = m.get("vllm:generation_tokens_total", 0)
        if t_full is None and run_n >= N:
            t_full, base_gen = now, gen
            print("all %d requests running at t=%.1f s (waiting %d)" % (N, now - trace[0]["t"],
                                                                    m.get("vllm:num_requests_waiting", 0)), flush=True)
        pos = (gen - base_gen) / N if t_full else 0
        if now - last_print > 10:
            last_print = now
            print("  t=%6.1f running %3d waiting %3d kv %.3f preempt %d gen_tok %d pos~%.0f" % (
                now - trace[0]["t"], run_n, m.get("vllm:num_requests_waiting", 0),
                m.get("vllm:kv_cache_usage_perc", 0), m.get("vllm:num_preemptions_total", 0), gen, pos), flush=True)
        if use_nsys and todo and t_full and pos >= todo[0] and run_n >= N:
            tag = "pos%d" % todo.pop(0)
            rep = "/tmp/prof_%s" % tag
            r = subprocess.run([nsys, "start", "--session=eka", "--output=" + rep, "--force-overwrite=true",
                                "--sample=none", "--cpuctxsw=none"],
                               capture_output=True, text=True)
            ta, g0 = time.time(), scrape().get("vllm:generation_tokens_total", 0)
            time.sleep(CAPTURE_S)
            tb, g1 = time.time(), scrape().get("vllm:generation_tokens_total", 0)
            r2 = subprocess.run([nsys, "stop", "--session=eka"], capture_output=True, text=True)
            step_ms = 1000 * (tb - ta) / max((g1 - g0) / N, 1e-9)
            print("  nsys capture %s: start rc %d %s | stop rc %d (%.1f s to write) | %d tokens in %.2f s while tracing"
                  " -> %.2f ms/step under nsys" % (tag, r.returncode, (r.stderr or "")[-300:], r2.returncode,
                                                  time.time() - tb, g1 - g0, tb - ta, step_ms), flush=True)
            captures.append((tag, rep, step_ms))
        time.sleep(0.5)
    print(open("/tmp/bench.log").read()[-5000:], flush=True)
    json.dump(trace, open(OUT + "/metrics_trace.json", "w"))
    print("\n==== SERVER LOG AFTER STARTUP (warnings / MoE / preemption)", flush=True)
    for line in open("/tmp/server.log").read().splitlines()[startup_lines:]:
        if re.search(r"(?i)warn|moe|preempt|error|config|cudagraph|backend", line):
            print("  | " + line.rstrip()[:400], flush=True)
    srv.terminate()
    try:
        srv.wait(timeout=120)
    except Exception:
        srv.kill()
    summary = []
    for tag, rep, step_ms in captures:
        f = rep + ".nsys-rep"
        if not os.path.exists(f):
            print("missing report", f, glob.glob(rep + "*"), flush=True)
            continue
        sq = rep + ".sqlite"
        subprocess.run([nsys, "export", "--type=sqlite", "--force-overwrite=true", "--output=" + sq, f],
                       capture_output=True, text=True)
        res = analyze_capture(sq, tag, step_ms)
        if res:
            summary.append(res)
        for x in (f, sq):
            shutil.copy(x, OUT)
    json.dump(summary, open(OUT + "/capture_summary.json", "w"))
    VOL.commit()


@app.local_entrypoint()
def main():
    run.remote()


@app.local_entrypoint()
def fused():
    run.remote(variant_env={"EKA_FUSE_MOE": "1", "EKA_BF16_ROUTER": "1", "EKA_DF11": "1",
                            "TORCH_EXTENSIONS_DIR": "/tmp/torch_ext"}, extra_args=[], fused_file=True,
               out_dir="/vol/out/prof_b100_fused")
