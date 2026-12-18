# eka-fast-h100-vllm-plugin (`eka-vllm-fast` v0.2.0)

Drop-in vLLM `0.31.0` plugin (`vllm.general_plugins`) that accelerates batched BF16 serving of [soketlabs/EKA-1](https://huggingface.co/soketlabs/EKA-1) on a single **NVIDIA H100 80 GB**, keeping BF16 maths and lossless weights while delivering up to **+17–20% faster decode (`tok/s`)** at 3K–10K, **+16.9% vs Stock vLLM / +48.9% vs the EKA-1 Technical Report at 64K**, and **+10.98 GiB freed for KV cache (`2.70M -> 3.81M` tokens, zero preemptions at 64K)**.

EKA-1 is a 52-layer hybrid model: 23 Mamba-2 layers, 23 latent-MoE layers (128 experts, top-6), 6 MLA attention layers, a 256k vocabulary, and one MTP head.

> Numbers come from Modal NVIDIA H100 80 GB containers (`NVIDIA H100 80GB HBM3`, `81,559 MiB`), driven with official `vllm bench serve` (`--request-rate inf`, `--ignore-eos`, 100 concurrent prompts, **no MTP**). Modal H100 bandwidth varies slightly between containers, so A/B tables specify same-container runs.

---

## Benchmark results (`eka-vllm-fast` vs Stock vLLM vs EKA-1 Technical Report)

| Workload (100 concurrent, 1 × H100 80 GB, BF16, no MTP) | System | Output tok/s | Mean TPOT | Mean TTFT | KV cache / Preemptions |
|---|---|---:|---:|---:|---|
| **EKA-1 Report (§6.5, Random)** | Soket Report vLLM (`1K` / `7K` / `64K`) | `~3.9K` / `~4.6K` / **`3,087`** | `24.3` / `23.0` / **`30.0 ms`** | — | `~0.26 GiB / 64K seq` |
| **EKA-1 Report (§6.5, Random)** | Soket Report SGLang v0.4.6 (`7K` / `64K`) | `3,133` / `2,583` | `12.9 ms` (`64K`) | `11.4 s` (`1K`) | concurrency capped (~64) |
| **10K SPEED-Bench** (`throughput_1k`, 10,240 out) | Stock vLLM `v0.31.0` (standalone) | `4,695.7` | `21.03 ms` | `2.63 s` | `2.70M` tok (`21.11 GiB`), `0` preempts |
| **10K SPEED-Bench** (same-container A/B) | Stock vLLM `v0.31.0` (`V0_base`) | `4,666.7` | `21.29 ms` | `1.32 s` | `2.70M` tok (`21.11 GiB`), `0` preempts |
| **10K SPEED-Bench** (same-container A/B) | Fused MoE + BF16 router + DF11 (`V6`) | **`5,592.0`** (**+20.1% TPOT**) | **`17.73 ms`** | `1.47 s` | `3.78M` tok (`29.60 GiB`), `0` preempts |
| **3K SPEED-Bench** (`throughput_1k`, 3,072 out) | `eka-vllm-fast` v0.2.0 (`off` vs **`eka_fast`**) | `4,684.1` -> **`5,470.5`** (**+16.8%**) | `20.87` -> **`17.79 ms`** | `1.38` -> `1.43 s` | `2.70M` -> **`3.81M`** tok (`+10.98 GiB`) |
| **3K Random** (`1,024 -> 3,072` out) | `eka-vllm-fast` v0.2.0 (**`eka_fast`**) | **`5,556.3`** (**+18.6% vs 3K stock**) | **`17.57 ms`** | `1.25 s` | `3.81M` tok (`29.84 GiB`) |
| **64K Soak** (`throughput_1k`, 62,464 out, mem `0.95`) | Stock vLLM `v0.31.0` | `3,931.6` | `25.21 ms` | `3.72 s` | `99.72%` peak KV, **`10` preempts** (`1,588.8 s`) |
| **64K Soak** (`throughput_1k`, 62,464 out, mem `0.95`) | **`eka-vllm-fast` v0.2.0 (`eka_fast`)** | **`4,595.1`** (**+16.9% vs Stock / +48.9% vs Report**) | **`21.70 ms`** | `3.87 s` | **`75.87%` peak KV, `0` preempts (`1,359.4 s`)** |

* `V7` in the 10K A/B (adding `eka_small_fuse` before v0.2.0 packaging) reached **`5,631.3 tok/s`** (`17.61 ms`, `+20.9%` vs `V0_base`).
* In v0.2.0 mixed prefix-cache + staggered workload (`--enable-prefix-caching`, `--max-model-len 65536`, `--request-rate 8`), `eka_fast` achieved `0` preemptions, `1,728.3 tok/s` (`16.54 ms` TPOT), and teacher-forced top-1 agreement `0.9775` vs stock self-agreement `0.9780` ([`logs/plugin_test/verify_3a_summary.json`](logs/plugin_test/verify_3a_summary.json)).

### 64K Soak: `1K`-token interval breakdown

From [`logs/plugin_test/intervals_64k_1k.csv`](logs/plugin_test/intervals_64k_1k.csv) and [`logs/plugin_test/intervals_64k_stock_1k.csv`](logs/plugin_test/intervals_64k_stock_1k.csv) (`100` concurrent SPEED-Bench `throughput_1k` prompts up to `2,343` input tokens + `62,464` generated tokens, `--max-model-len 65536`, `--gpu-memory-utilization 0.95`):

| Generated stretch | Stock vLLM TPOT / tok/s | `eka-vllm-fast` v0.2.0 TPOT / tok/s | What happens |
|---|---:|---:|---|
| `0–1K` (`0–1024`) | `21.01 ms` / `4,033.9 tok/s` | **`17.55 ms` / `4,663.8 tok/s`** | Includes prefill burst |
| `1K–2K` (`1024–2048`) | `20.76 ms` / `4,744.4 tok/s` | **`17.11 ms` / `5,762.9 tok/s`** | Steady decode |
| `9K–10K` (`9216–10240`) | `21.82 ms` / `4,514.3 tok/s` | **`18.30 ms` / `5,390.3 tok/s`** | Steady decode |
| `30K–31K` (`30720–31744`) | `25.10 ms` / `3,924.3 tok/s` | **`21.64 ms` / `4,556.0 tok/s`** | Mid-context |
| `58K–59K` (`59392–60416`) | `29.28 ms` / `3,364.0 tok/s` | — | Last pre-thrash stretch for stock |
| `60K–61K` (`60416–61440`) | `32.00 ms` / `1,420.2 tok/s` | **`26.33 ms` / `3,744.7 tok/s`** | Stock KV hits `99.72%`, evicts & stalls |
| `61.4K–62.5K` (`61440–62452/62464`) | `34.73 ms` / `2,200.5 tok/s` | **`26.57 ms` / `3,706.4 tok/s`** | `eka_fast` finishes with **`0` preemptions** (`75.87%` max KV) |

Total wall duration across all 100 × 62,464 requests drops from **`1,588.8 s`** (Stock vLLM) to **`1,359.4 s`** (`eka_fast`).

---

## Why it is faster (profile + design)

Nsight Systems profiling at batch 100 (`logs/eka_profile_b100_run2.log`) showed why standard vLLM hits a wall on EKA-1:
* Routing top-6 over 128 experts picks ~600 expert slices per step, reading almost all **`44.1 GB`** of BF16 expert weights every step at **`~3.2 TB/s`** (`13.60 ms` of a `20.5 ms` step = 64%), already saturated near H100 HBM bandwidth peak.
* Dense projections (`2.33 ms`), small glue kernels (`1.56 ms` across ~480 launches), routing (`0.62 ms`), and Mamba-2 state updates (`1.62 ms`, BF16 state at `~3.0 TB/s`) account for the remainder.

### Optimizations enabled by `{"eka_fast": true}`

| Config flag (`--additional-config`) | Mechanism | Impact |
|---|---|---|
| `eka_fuse_moe` | Replaces vLLM's generic MoE runner with a fused latent-MoE block: merged input matmul (`x @ [fc1_latent \| shared_gate_up (\| router)]^T`), single K-concatenated output matmul (`[norm(routed) \| act(shared)] @ [fc2_latent \| shared_down]^T`, summing routed + shared directly), vLLM `topk_sigmoid` fused router, and direct Triton/CUDA expert calls. | Cuts dense/glue launches (~1 ms saved, verified `+5.3%` solo). |
| `eka_bf16_router` | Folds router matmul into the BF16 merged input matmul (keeping correction bias FP32). | Eliminates separate CUDA-core FP32 SGEMM launch. |
| `eka_df11` | Compresses routed experts to **12.1 bits/weight** (sign+mantissa byte, 4-bit exponent offset + per-64-weight base exponent, pre-permuted in `mma.sync m16n8k16` fragment order) + CSR exact escapes, decoded in registers right inside `df11.cu`. Large prefill/mixed steps (`M > eka_df11_prefill_m`, default `512`) unpack to BF16 scratch for vLLM's Triton MoE so TTFT stays flat. | Cuts MoE HBM traffic ~24% and frees **~10.6–10.8 GiB** for KV cache. |
| `eka_small_fuse` | Interleaves gate/up at pack time and computes `SiLU * up * router_weight` in the gate/up DF11 epilogue. | Drops intermediate activation tensor & kernel launch. |
| `eka_embed_df11` | Lossless row-wise DF11 compression + CUDA gather kernel for `embed_tokens`. | Frees another **~332 MB** (10.98 GiB freed total). |
| `eka_tma_bf16` | Selective Hopper `wgmma` + 2D TMA BF16 kernel (`dense_wgmma.cu`) for dense projections that outperform cuBLAS (`mla.fused_qkv_a_proj`, `mla.q_b_proj`, `mamba.out_proj`). | Speeds up remaining dense projections. |

Full BF16 profiling, dtype audit, and DF11 exponent analysis writeup: [`docs/BF16_BATCH100_SUMMARY.md`](docs/BF16_BATCH100_SUMMARY.md).

### Lossless guarantees & verification

* **Exact escapes:** The `~0.02%` of expert weights (`~0.0045%` of embeddings) below the 15-exponent window are stored in a per-row CSR list and patched exact in FP32 before rounding (`a * (true - clamped)`), or written bit-for-bit on unpack/gather.
* **Bit-exact unpack & cuBLAS check (`logs/eka_plugin_unit_run1.log`):** Tested on real EKA-1 layers (1, 27, 51 `w13`, `w2`, `w13-interleaved`) — `9/9` unpack checks equaled original BF16 bit-for-bit (`True`), and routed DF11 matmuls matched cuBLAS BF16 on `99.9995%–99.9999%` of outputs with equal max error vs FP32.
* **Teacher-forced agreement:** `0.9755–0.9775` vs stock vLLM greedy references, matching stock vLLM's own prefill-vs-decode self-agreement floor (`0.9778–0.9786`).

---

## Install & usage

Requires **vLLM `0.31.0`** with Soket's EKA hotpatch installed (`hotpatch_vllm.py` from `soketlabs/EKA-1`) on **NVIDIA H100 (`sm_90a`)**.

### Install plugin

```bash
cd eka_vllm_fast
CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST="9.0a" pip install --no-build-isolation .
```

If NVCC/build tools are absent (`EKA_FAST_NO_BUILD=1 pip install --no-deps .`), the bundled `csrc/*.cu` sources JIT-compile on first load.

### Serve with vLLM

```bash
vllm serve <EKA-1-dir> \
  --trust-remote-code \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 65536 \
  --additional-config '{"eka_fast": true}'
```

Without `--additional-config`, the plugin defaults to running the stock Soket code path unchanged.

---

## Repository structure

* [`eka_vllm_fast/`](eka_vllm_fast/README.md) — installable Python/CUDA vLLM plugin package (`__init__.py`, `model.py`, `df11.py`, `csrc/df11.cu`, `csrc/dense_wgmma.cu`, `csrc/bindings.cpp`, `setup.py`, `pyproject.toml`).
* [`docs/BF16_BATCH100_SUMMARY.md`](docs/BF16_BATCH100_SUMMARY.md) — batch-100 Nsight Systems breakdown, FP32/BF16 dtype audit, fusion A/B tests, and DF11 exponent compression measurements.
* `scripts/` — Modal H100 runners for baselines, profiling, DF11/TMA benchmarks, and plugin verification (`eka_plugin_test.py`, `eka_verify_kernels.py`, `eka_verify_serving.py`, `eka_long_gen.py`, `eka_profile_b100.py`, `eka_fuse_ab.py`, `eka_fused/`).
* `logs/` — scrubbed run logs and structured summaries (`logs/plugin_test/summary.json`, `verify_3a_summary.json`, `intervals_64k_1k.csv/json`, `intervals_64k_stock_1k.csv/json`).

```bash
pip install modal && modal setup
modal run scripts/eka_plugin_test.py::unit_main     # lossless bit-exact unpack & cuBLAS check
modal run scripts/eka_plugin_test.py::main          # 3K A/B (stock vs eka_fast)
modal run scripts/eka_verify_serving.py::main_3b    # 100 x 64K soak benchmark
modal run scripts/eka_verify_kernels.py::main       # boundary, CUDA Graph & compute-sanitizer checks
```

## Acknowledgements

* [Soket Labs](https://huggingface.co/soketlabs/EKA-1) for EKA-1 and its vLLM hotpatch (`EKA-1 Technical Report` §6.5 figures quoted for comparison).
* [NVIDIA SPEED-Bench](https://huggingface.co/datasets/nvidia/SPEED-Bench) for the `throughput_1k` workload.

## License

Apache-2.0 (see `LICENSE`). EKA-1 model weights are published separately by Soket Labs under Apache-2.0 and are not included here.
