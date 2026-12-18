"""eka_verify_serving.py -- Serving verification (Item 3a) and 100 x 64K long-gen soak (Item 3b) for eka_vllm_fast v0.2.0.

Item 3a (`main_3a` / `verify_3a`):
  - P0_stock reference greedy outputs & teacher-forced self-agreement (max_model_len=65536, gpu_mem=0.95)
  - P1_eka_fast_64k_prefix (`{"eka_fast": true}` + `--enable-prefix-caching` + `--max-model-len 65536`):
      * Teacher-forced top-1 agreement vs P0_stock
      * Prefix-cache hit check (repeat prompt batch, inspect `/metrics` prefix_cache_hits/queries)
      * Staggered mixed prefill+decode workload (`random` input/output range, `--request-rate 8`, 48 reqs)
  - Individual flag isolation smoke tests (`eka_embed_df11`, `eka_tma_bf16`, `eka_small_fuse` + `eka_df11`)

Item 3b (`main_3b` / `soak_64k`):
  - 100 concurrent requests (`--request-rate inf`), SPEED-Bench `throughput_1k`, `--ignore-eos`,
    max_output_len = `65536 - max_prompt_len` (fits cleanly inside EKA-1 `max_position_embeddings=65536`)
  - Polls `/metrics` every 10s for running, waiting, preemptions, KV cache usage %
  - Saves `--save-result --save-detailed` JSON, `1K`-interval CSV & JSON (`ms/tok`, `agg tok/s`),
    metrics timeline JSON, and `generations_64k_eka_fast_v2.jsonl` to `/vol/out/plugin_test/`.
"""
import csv
import json
import os
import subprocess
import sys
import threading
import time

import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = (
    "https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
    "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
)
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/vol/out/plugin_test"
SUBSET = "throughput_1k"


def _bake():
    from huggingface_hub import snapshot_download

    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run(
        [sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"],
        cwd=os.path.join(p, "vllm_patch"),
        check=True,
    )


image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow")
    .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
    .pip_install(
        "torchcodec==0.17.0+cu126",
        index_url="https://download.pytorch.org/whl/cu126",
        extra_options="--no-deps --force-reinstall",
    )
    .run_function(_bake)
    .pip_install("pandas", "datasets")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/vol/hf",
            "EKA_PRINT_ARCH": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "CUDA_HOME": "/usr/local/cuda",
        }
    )
    .add_local_dir(
        os.path.join(os.path.dirname(HERE), "eka_vllm_fast"),
        "/root/eka_vllm_fast",
        copy=True,
        ignore=["**/__pycache__", "**/build", "**/*.egg-info"],
    )
    .run_commands(
        "cd /root/eka_vllm_fast && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0a pip install --no-build-isolation . && cd / "
        "&& python -c 'import torch, eka_vllm_fast._C as c; print(\"prebuilt ext:\", c.__file__)'"
    )
)

app = modal.App("eka1-verify-serving")


def _write_speedbench_jsonl(subset, out_dir):
    import pyarrow.parquet as pq

    rows = pq.read_table(f"/vol/inputs/speedbench/{subset}.parquet").to_pylist()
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


def _tokenize_prompts(texts):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("/vol/repo", trust_remote_code=True)
    ids_list = []
    for p in texts:
        r = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=True)
        if hasattr(r, "keys"):
            r = r["input_ids"]
        ids_list.append([int(x) for x in r])
    return ids_list


def _start_server(args_extra, log_path, name, max_model_len=65536, gpu_mem=0.95):
    import urllib.request

    env = dict(os.environ)
    env["VLLM_CACHE_ROOT"] = "/tmp/vcache_" + name
    env["TORCH_EXTENSIONS_DIR"] = "/tmp/torch_ext"
    log = open(log_path, "w")
    cmd = [
        "vllm",
        "serve",
        "/vol/repo",
        "--trust-remote-code",
        "--dtype",
        "bfloat16",
        "--served-model-name",
        "eka",
        "--port",
        "8000",
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        "128",
        "--gpu-memory-utilization",
        str(gpu_mem),
        "--seed",
        "0",
    ] + list(args_extra)
    srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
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


def _stop_server(srv):
    if srv is None:
        return
    srv.terminate()
    try:
        srv.wait(timeout=120)
    except Exception:
        srv.kill()
        srv.wait()
    time.sleep(5)


def _print_interesting_logs(log_path):
    for line in open(log_path).read().splitlines():
        if any(
            k in line
            for k in (
                "EKA ",
                "eka_vllm_fast",
                "KV cache memory",
                "GPU KV cache size",
                "Maximum concurrency",
                "attention backend",
                "Traceback",
                "ERROR",
            )
        ):
            print("  | " + line.strip()[-220:], flush=True)


def _post(path, body, timeout=900):
    import urllib.request

    req = urllib.request.Request(
        "http://127.0.0.1:8000" + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())


def _par(fn, n):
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


def _gen_ids(prompt_ids, n_new=200):
    def one(i):
        r = _post(
            "/v1/completions",
            {
                "model": "eka",
                "prompt": prompt_ids[i],
                "max_tokens": n_new,
                "temperature": 0.0,
                "logprobs": 1,
                "return_tokens_as_token_ids": True,
            },
        )
        return [int(t.split(":")[-1]) for t in r["choices"][0]["logprobs"]["tokens"]]

    return _par(one, len(prompt_ids))


def _teacher_forced(prompt_ids, gens):
    def one(i):
        p_len = len(prompt_ids[i])
        r = _post(
            "/v1/completions",
            {
                "model": "eka",
                "prompt": prompt_ids[i] + gens[i],
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": 1,
            },
        )
        pl = r["choices"][0].get("prompt_logprobs") or r.get("prompt_logprobs")
        hit = tot = 0
        for j, tok in enumerate(gens[i]):
            d = pl[p_len + j]
            if not d:
                continue
            ent = d.get(str(tok))
            tot += 1
            hit += int(ent is not None and ent.get("rank") == 1)
        return hit, tot

    res = _par(one, len(prompt_ids))
    ok = [x for x in res if isinstance(x, tuple)]
    errs = [x for x in res if not isinstance(x, tuple)]
    if errs:
        print(f"  teacher-forced errors: {len(errs)} (first: {errs[0]!r})", flush=True)
    return sum(x[0] for x in ok) / max(sum(x[1] for x in ok), 1), sum(x[1] for x in ok)


def _fetch_metrics():
    import urllib.request

    text = urllib.request.urlopen("http://127.0.0.1:8000/metrics", timeout=5).read().decode("utf-8", errors="ignore")
    parsed = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        key = parts[0].split("{")[0]
        try:
            val = float(parts[-1])
        except ValueError:
            continue
        parsed[key] = parsed.get(key, 0.0) + val
    return parsed


def _compute_stretches(bench_json_path):
    import numpy as np

    d = json.load(open(bench_json_path))
    times = [tf + np.concatenate([[0.0], np.cumsum(it)]) for it, tf in zip(d["itls"], d["ttfts"])]
    top = min(len(t) for t in times)
    rows = []
    for a in range(0, top, 1024):
        b = min(a + 1024, top)
        s = np.array([t[a] for t in times])
        e = np.array([t[b - 1] for t in times])
        per = (e - s) / max(b - 1 - a, 1)
        agg = len(times) * (b - a) / (e.max() - s.min()) if a else len(times) * b / e.max()
        rows.append(
            {
                "start_tok": int(a),
                "end_tok": int(b),
                "mean_tpot_ms": round(float(1000.0 * per.mean()), 4),
                "agg_tok_s": round(float(agg), 2),
            }
        )
    return d, rows


def _run_bench(cmd, label):
    rc = subprocess.run(cmd, capture_output=True, text=True)
    if rc.returncode != 0:
        print(f"  [{label}] bench failed rc={rc.returncode}:", rc.stdout[-1500:], rc.stderr[-1500:], flush=True)
        return False
    return True


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=2 * 3600, memory=131072)
def verify_3a():
    VOL.reload()
    os.makedirs(OUT, exist_ok=True)
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    texts = _write_speedbench_jsonl(SUBSET, "/tmp/speedbench")
    prompt_ids_32 = _tokenize_prompts(texts[:32])
    prompt_ids_16 = prompt_ids_32[:16]

    summary = {"variants": {}}

    # 1. Stock reference (max_model_len=65536, gpu_mem=0.95) for teacher-forced ref
    print("\n" + "=" * 90 + "\n[3a-0] P0_stock_64k reference", flush=True)
    srv, t_up = _start_server([], "/tmp/srv_3a_p0.log", "3a_p0", max_model_len=65536, gpu_mem=0.95)
    assert srv is not None, "P0_stock_64k failed to start"
    _print_interesting_logs("/tmp/srv_3a_p0.log")
    ref_gen = _gen_ids(prompt_ids_32, n_new=200)
    assert all(isinstance(x, list) for x in ref_gen), f"ref_gen failed: {ref_gen[0]!r}"
    tf_self, tf_self_n = _teacher_forced(prompt_ids_32, ref_gen)
    print(f"  up={t_up:.0f}s | self teacher-forced={tf_self:.4f} over {tf_self_n} pos", flush=True)
    summary["variants"]["P0_stock_64k"] = {"up_s": round(t_up, 1), "tf_self": round(tf_self, 4), "tf_n": tf_self_n}
    _stop_server(srv)

    # 2. Full eka_fast + --enable-prefix-caching + --max-model-len 65536 + mixed staggered rate=8
    print("\n" + "=" * 90 + "\n[3a-1] P1_eka_fast_64k_prefix + mixed rate=8", flush=True)
    args = ["--additional-config", '{"eka_fast": true}', "--enable-prefix-caching"]
    srv, t_up = _start_server(args, "/tmp/srv_3a_p1.log", "3a_p1_prefix", max_model_len=65536, gpu_mem=0.95)
    assert srv is not None, "P1_eka_fast_64k_prefix failed to start"
    _print_interesting_logs("/tmp/srv_3a_p1.log")
    tf_p1, tf_p1_n = _teacher_forced(prompt_ids_32, ref_gen)
    print(f"  up={t_up:.0f}s | teacher-forced vs P0={tf_p1:.4f} over {tf_p1_n} pos", flush=True)

    # Prefix-cache check: run the same 16 prompts twice
    m_before = _fetch_metrics()
    _ = _gen_ids(prompt_ids_16, n_new=64)
    _ = _gen_ids(prompt_ids_16, n_new=64)
    m_after = _fetch_metrics()
    hits_delta = m_after.get("vllm:prefix_cache_hits_total", m_after.get("vllm:gpu_prefix_cache_hits_total", 0.0)) - m_before.get(
        "vllm:prefix_cache_hits_total", m_before.get("vllm:gpu_prefix_cache_hits_total", 0.0)
    )
    queries_delta = m_after.get("vllm:prefix_cache_queries_total", m_after.get("vllm:gpu_prefix_cache_queries_total", 0.0)) - m_before.get(
        "vllm:prefix_cache_queries_total", m_before.get("vllm:gpu_prefix_cache_queries_total", 0.0)
    )
    print(f"  prefix cache deltas: hits={hits_delta:.0f} queries={queries_delta:.0f}", flush=True)

    # Staggered mixed prefill+decode workload
    mixed_file = "bench_3a_mixed_eka_fast.json"
    mixed_cmd = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--base-url",
        "http://127.0.0.1:8000",
        "--model",
        "eka",
        "--tokenizer",
        "/vol/repo",
        "--trust-remote-code",
        "--dataset-name",
        "random",
        "--random-input-len",
        "2048",
        "--random-output-len",
        "512",
        "--random-range-ratio",
        "0.5",
        "--num-prompts",
        "48",
        "--request-rate",
        "8",
        "--ignore-eos",
        "--seed",
        "7",
        "--num-warmups",
        "2",
        "--percentile-metrics",
        "ttft,tpot,itl",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        OUT,
        "--result-filename",
        mixed_file,
        "--disable-tqdm",
    ]
    ok_mixed = _run_bench(mixed_cmd, "mixed_rate8")
    m_post = _fetch_metrics()
    mixed_info = {}
    if ok_mixed:
        dm = json.load(open(os.path.join(OUT, mixed_file)))
        mixed_info = {
            "completed": dm.get("completed"),
            "output_throughput": round(dm["output_throughput"], 2),
            "mean_tpot_ms": round(dm["mean_tpot_ms"], 3),
            "mean_ttft_ms": round(dm["mean_ttft_ms"], 2),
        }
        print(f"  mixed rate=8 result: {mixed_info}", flush=True)
    summary["variants"]["P1_eka_fast_64k_prefix"] = {
        "up_s": round(t_up, 1),
        "tf_vs_p0": round(tf_p1, 4),
        "tf_n": tf_p1_n,
        "prefix_hits_delta": hits_delta,
        "prefix_queries_delta": queries_delta,
        "preemptions_total": m_post.get("vllm:num_preemptions_total", 0.0),
        "mixed_rate8": mixed_info,
    }
    assert ok_mixed, "Mixed rate=8 workload failed"
    _stop_server(srv)

    # 3. Flag isolation smoke tests (16 prompts TF + 24 prompts mixed rate=8)
    flag_cases = [
        ("T1_embed_df11", '{"eka_embed_df11": true}'),
        ("T2_tma_bf16", '{"eka_tma_bf16": true}'),
        ("T3_small_fuse", '{"eka_fuse_moe": true, "eka_df11": true, "eka_small_fuse": true}'),
    ]
    for cname, cfg in flag_cases:
        print("\n" + "=" * 90 + f"\n[3a-flag] {cname}  cfg={cfg}", flush=True)
        srv, t_up = _start_server(["--additional-config", cfg], f"/tmp/srv_{cname}.log", cname, max_model_len=12288, gpu_mem=0.90)
        assert srv is not None, f"{cname} failed to start"
        _print_interesting_logs(f"/tmp/srv_{cname}.log")
        tf_c, tf_cn = _teacher_forced(prompt_ids_16, ref_gen[:16])
        smoke_file = f"bench_3a_{cname}.json"
        smoke_cmd = [
            "vllm",
            "bench",
            "serve",
            "--backend",
            "vllm",
            "--base-url",
            "http://127.0.0.1:8000",
            "--model",
            "eka",
            "--tokenizer",
            "/vol/repo",
            "--trust-remote-code",
            "--dataset-name",
            "random",
            "--random-input-len",
            "512",
            "--random-output-len",
            "256",
            "--num-prompts",
            "24",
            "--request-rate",
            "8",
            "--ignore-eos",
            "--seed",
            "11",
            "--num-warmups",
            "1",
            "--percentile-metrics",
            "ttft,tpot,itl",
            "--save-result",
            "--result-dir",
            OUT,
            "--result-filename",
            smoke_file,
            "--disable-tqdm",
        ]
        ok_s = _run_bench(smoke_cmd, cname)
        assert ok_s, f"{cname} smoke bench failed"
        ds = json.load(open(os.path.join(OUT, smoke_file)))
        print(f"  up={t_up:.0f}s | tf={tf_c:.4f} ({tf_cn} pos) | tok/s={ds['output_throughput']:.1f} | tpot={ds['mean_tpot_ms']:.2f}ms", flush=True)
        summary["variants"][cname] = {
            "up_s": round(t_up, 1),
            "tf_vs_p0": round(tf_c, 4),
            "tf_n": tf_cn,
            "completed": ds.get("completed"),
            "output_throughput": round(ds["output_throughput"], 2),
            "mean_tpot_ms": round(ds["mean_tpot_ms"], 3),
        }
        _stop_server(srv)

    out_sum = os.path.join(OUT, "verify_3a_summary.json")
    json.dump(summary, open(out_sum, "w"), indent=2)
    VOL.commit()
    print("\nALL 3A CHECKS PASSED. Saved:", out_sum, flush=True)


def _run_soak_64k(args_extra, tag, bench_name, csv_name, json_name, gen_name):
    VOL.reload()
    os.makedirs(OUT, exist_ok=True)
    subprocess.run([sys.executable, "test_hotpatch.py", "check"], cwd=os.path.join(CODE_DIR, "vllm_patch"), check=True)
    texts = _write_speedbench_jsonl(SUBSET, "/tmp/speedbench")
    prompt_ids = _tokenize_prompts(texts)
    max_p = max(len(x) for x in prompt_ids)
    # Keep total sequence strictly <= 65536 (EKA-1 max_position_embeddings) with safety margin, rounded to 1K multiple
    safe_gen = ((65536 - max_p - 64) // 1024) * 1024
    print(f"[{tag}] SPEED-Bench {SUBSET}: {len(texts)} prompts, max_prompt_len={max_p}, soak_gen={safe_gen}", flush=True)

    srv, t_up = _start_server(
        args_extra,
        f"/tmp/srv_64k_{tag}.log",
        f"64k_{tag}",
        max_model_len=65536,
        gpu_mem=0.95,
    )
    assert srv is not None, f"64K {tag} server failed to start"
    _print_interesting_logs(f"/tmp/srv_64k_{tag}.log")
    print(f"[{tag}] 64K server up in {t_up:.0f}s", flush=True)

    # Background /metrics poller every 10s
    stop_poll = threading.Event()
    metrics_log = []
    t_poll0 = time.time()

    def poller():
        while not stop_poll.is_set():
            try:
                m = _fetch_metrics()
                row = {
                    "t_s": round(time.time() - t_poll0, 1),
                    "running": m.get("vllm:num_requests_running", 0.0),
                    "waiting": m.get("vllm:num_requests_waiting", 0.0),
                    "preemptions": m.get("vllm:num_preemptions_total", 0.0),
                    "kv_perc": round(100.0 * m.get("vllm:kv_cache_usage_perc", 0.0), 2),
                }
                metrics_log.append(row)
                if len(metrics_log) % 6 == 1:
                    print(
                        f"  [metrics t={row['t_s']:6.0f}s] running={row['running']:.0f} waiting={row['waiting']:.0f} "
                        f"preempt={row['preemptions']:.0f} kv={row['kv_perc']:.1f}%",
                        flush=True,
                    )
            except Exception as e:
                print(f"  [metrics err] {e!r}", flush=True)
            stop_poll.wait(10.0)

    pt = threading.Thread(target=poller, daemon=True)
    pt.start()

    cmd = [
        "vllm",
        "bench",
        "serve",
        "--backend",
        "vllm",
        "--base-url",
        "http://127.0.0.1:8000",
        "--model",
        "eka",
        "--tokenizer",
        "/vol/repo",
        "--trust-remote-code",
        "--dataset-name",
        "speed_bench",
        "--dataset-path",
        "/tmp/speedbench",
        "--speed-bench-dataset-subset",
        SUBSET,
        "--speed-bench-output-len",
        str(safe_gen),
        "--num-prompts",
        "100",
        "--request-rate",
        "inf",
        "--ignore-eos",
        "--seed",
        "0",
        "--num-warmups",
        "2",
        "--percentile-metrics",
        "ttft,tpot,itl",
        "--save-result",
        "--save-detailed",
        "--result-dir",
        OUT,
        "--result-filename",
        bench_name,
        "--disable-tqdm",
    ]
    ok = _run_bench(cmd, f"soak_64k_{tag}")
    stop_poll.set()
    pt.join(timeout=5)
    _stop_server(srv)
    assert ok, f"64K soak {tag} bench failed"

    bench_path = os.path.join(OUT, bench_name)
    d, rows = _compute_stretches(bench_path)

    # Save 1K-interval CSV & JSON (plus summary stats)
    csv_path = os.path.join(OUT, csv_name)
    with open(csv_path, "w", newline="") as cf:
        w = csv.DictWriter(cf, fieldnames=["start_tok", "end_tok", "mean_tpot_ms", "agg_tok_s"])
        w.writeheader()
        w.writerows(rows)

    intervals_json = {
        "variant": tag,
        "server_up_s": round(t_up, 1),
        "max_prompt_len": max_p,
        "target_output_len": safe_gen,
        "completed": d.get("completed"),
        "duration": round(d.get("duration", 0.0), 2),
        "output_throughput": round(d["output_throughput"], 2),
        "total_token_throughput": round(d["total_token_throughput"], 2),
        "mean_tpot_ms": round(d["mean_tpot_ms"], 3),
        "p99_tpot_ms": round(d.get("p99_tpot_ms", 0.0), 3),
        "mean_ttft_ms": round(d["mean_ttft_ms"], 2),
        "p99_ttft_ms": round(d.get("p99_ttft_ms", 0.0), 2),
        "max_preemptions": max((r["preemptions"] for r in metrics_log), default=0.0),
        "max_waiting": max((r["waiting"] for r in metrics_log), default=0.0),
        "max_kv_perc": max((r["kv_perc"] for r in metrics_log), default=0.0),
        "intervals_1k": rows,
        "metrics_timeline": metrics_log,
    }
    json.dump(intervals_json, open(os.path.join(OUT, json_name), "w"), indent=2)

    # Save extracted generations JSONL for convenient inspection
    gen_jsonl = os.path.join(OUT, gen_name)
    gens = d.get("generated_texts", [])
    in_lens = d.get("input_lens", [])
    out_lens = d.get("output_lens", [])
    ttfts = d.get("ttfts", [])
    with open(gen_jsonl, "w", encoding="utf-8") as gf:
        for i, txt in enumerate(gens):
            rec = {
                "prompt_idx": i,
                "input_len": in_lens[i] if i < len(in_lens) else None,
                "output_len": out_lens[i] if i < len(out_lens) else None,
                "ttft_s": ttfts[i] if i < len(ttfts) else None,
                "generated_text": txt,
            }
            gf.write(json.dumps(rec, ensure_ascii=False) + "\n")

    VOL.commit()
    print(
        f"\n[{tag}] 64K SOAK DONE: completed={d.get('completed')} | output_tok/s={d['output_throughput']:.1f} "
        f"| mean_tpot={d['mean_tpot_ms']:.2f}ms | mean_ttft={d['mean_ttft_ms']:.0f}ms "
        f"| max_preempt={intervals_json['max_preemptions']} | max_kv={intervals_json['max_kv_perc']}%",
        flush=True,
    )
    for r in rows[::4] + ([rows[-1]] if len(rows) % 4 != 1 else []):
        print(f"  {r['start_tok']:5d}-{r['end_tok']:5d}  TPOT {r['mean_tpot_ms']:6.2f} ms  agg {r['agg_tok_s']:6.0f} tok/s", flush=True)


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=4 * 3600, memory=131072)
def soak_64k():
    _run_soak_64k(
        ["--additional-config", '{"eka_fast": true}'],
        "eka_fast_v2",
        "bench_64k_eka_fast_v2.json",
        "intervals_64k_1k.csv",
        "intervals_64k_1k.json",
        "generations_64k_eka_fast_v2.jsonl",
    )


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=4 * 3600, memory=131072)
def soak_64k_stock():
    _run_soak_64k(
        [],
        "stock",
        "bench_64k_stock.json",
        "intervals_64k_stock_1k.csv",
        "intervals_64k_stock_1k.json",
        "generations_64k_stock.jsonl",
    )


@app.local_entrypoint()
def main_3a():
    verify_3a.remote()


@app.local_entrypoint()
def main_3b():
    soak_64k.remote()


@app.local_entrypoint()
def main_3b_stock():
    soak_64k_stock.remote()


@app.local_entrypoint()
def main():
    verify_3a.remote()
    soak_64k.remote()
