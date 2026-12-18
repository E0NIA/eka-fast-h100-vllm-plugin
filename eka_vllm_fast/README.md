# eka-vllm-fast (v0.2.0)

vLLM plugin (`vllm.general_plugins`) that accelerates batched BF16 decoding of [soketlabs/EKA-1](https://huggingface.co/soketlabs/EKA-1) on NVIDIA H100 while preserving BF16 maths and lossless weights.

All benchmarks below were run on **1 × H100 80 GB**, **vLLM 0.31.0** with Soket's EKA hotpatch, **100 concurrent requests** (`--request-rate inf`, `--ignore-eos`), driven by `vllm bench serve`, with **no MTP**.

## Benchmark summary (`eka_vllm_fast` vs Stock vLLM vs EKA-1 Technical Report)

| Workload (100 concurrent, 1×H100, BF16) | EKA-1 Report (vLLM §6.5, random) | Stock vLLM v0.31.0 | `{"eka_fast": true}` (v0.2.0) | Gain vs Stock / Report |
|---|---:|---:|---:|---|
| **3K SPEED-Bench** (`throughput_1k`, 3,072 out) | `24.3 -> 23.0 ms/tok` (`1K–7K`) | `4,684.1 tok/s` (`20.87 ms`) | **`5,470.5 tok/s`** (**`17.79 ms`**) | **+16.8% tok/s** (`-14.8%` TPOT) |
| **3K Random** (`1,024 -> 3,072` out) | `~3.9K -> 4.6K tok/s` | — | **`5,556.3 tok/s`** (**`17.57 ms`**) | **+18.6% vs 3K stock** |
| **64K Soak** (`throughput_1k`, 62,464 out, mem `0.95`) | `3,087 tok/s` (`30.0 ms/tok`) | `3,931.6 tok/s` (`25.21 ms`) | **`4,595.1 tok/s`** (**`21.70 ms`**) | **+16.9% vs Stock / +48.9% vs Report** |
| **64K tail (`60K–61K` / `61.4K–62.5K` interval)** | — | `1,420 / 2,201 tok/s` (`10` preempts) | **`3,745 / 3,706 tok/s`** (**`0` preempts**) | No KV thrashing (`75.9%` vs `99.7%` peak KV) |
| **KV cache capacity (`0.90` mem util)** | `~0.26 GiB / 64K seq` | `2.70M` tokens (`21.11 GiB`) | **`3.81M` tokens** (`29.84 GiB`) | **+41% tokens (`10.98 GiB` freed)** |

Additional measured runs in this repo:
* **10K SPEED-Bench** (`throughput_1k`, 10,240 out): Stock baseline `4,695.7 tok/s` (`21.03 ms` TPOT, `218.1 s`) vs same-container A/B (`4,666.7 tok/s`, `21.29 ms`) -> **`5,592.0 tok/s`** (`17.73 ms`, `+20.1%` TPOT improvement with fused MoE + BF16 router + DF11; `5,631.3 tok/s` / `17.61 ms` with `small_fuse`).
* **64K Soak 1K-interval progression (`eka_fast_v2` vs `stock`, `0.95` GPU mem):**
  * `1K–2K`: **`5,762.9 tok/s` (`17.11 ms`)** vs `4,744.4 tok/s` (`20.76 ms`)
  * `9K–10K`: **`5,390.3 tok/s` (`18.30 ms`)** vs `4,514.3 tok/s` (`21.82 ms`)
  * `30K–31K`: **`4,556.0 tok/s` (`21.64 ms`)** vs `3,924.3 tok/s` (`25.10 ms`)
  * `60K–61K`: **`3,744.7 tok/s` (`26.33 ms`)** vs `1,420.2 tok/s` (`32.00 ms`, preemptions begin)
  * `61.4K–62.5K`: **`3,706.4 tok/s` (`26.57 ms`)** vs `2,200.5 tok/s` (`34.73 ms`)
  * Total wall duration for `100 × 62,464` tokens: **`1,359.4 s`** (`0` waiting, `0` preemptions, `75.87%` max KV) vs **`1,588.8 s`** (`max 3` waiting, `10` preemptions, `99.72%` max KV).
* **Mixed prefix-cache + staggered workload** (`--enable-prefix-caching`, `--max-model-len 65536`, `--request-rate 8`): `0` preemptions, `1,728.3 tok/s` (`16.54 ms` TPOT), teacher-forced top-1 agreement **`0.9775`** vs stock self-agreement `0.9780`.

## Optimizations (`--additional-config`)

Everything is opt-in; without `--additional-config` the plugin executes the stock Soket model path. Pass `{"eka_fast": true}` or individual keys (or matching `EKA_*` environment variables):

| Key (`--additional-config`) | What it does |
|---|---|
| `eka_fast` | Enables `eka_fuse_moe`, `eka_bf16_router`, `eka_df11`, `eka_small_fuse`, `eka_embed_df11`, and `eka_tma_bf16`. |
| `eka_fuse_moe` | Replaces vLLM's generic MoE runner: single input matmul (`x @ [fc1_latent \| shared_gate_up (\| router)]^T`), single K-concatenated output matmul (routed + shared summed directly), `topk_sigmoid` fused router, and direct expert calls without per-layer glue ops. |
| `eka_bf16_router` | Folds the router projection into the BF16 merged input matmul (correction bias remains FP32). |
| `eka_df11` | Compresses routed experts to **12.1 bits/weight** (sign+mantissa byte, 4-bit exponent offset, base exponent per 64-weight run) pre-permuted in `mma.sync m16n8k16` fragment order and decoded in registers inside the CUDA matmul (`df11.cu`). Batches larger than `eka_df11_prefill_m` (default `512`) unpack to BF16 scratch and use vLLM's Triton MoE so prefill TTFT stays fast. |
| `eka_small_fuse` | Interleaves gate/up at pack time and computes `SiLU * up * router_weight` in the DF11 gate/up kernel epilogue, removing the intermediate activation buffer and kernel launch. |
| `eka_embed_df11` | Row-wise lossless DF11 compression + CUDA gather for `embed_tokens` (`~332 MB` freed). |
| `eka_tma_bf16` | Selective Hopper `wgmma` + 2D TMA BF16 kernel (`dense_wgmma.cu`) on dense shapes that beat cuBLAS (`mla.fused_qkv_a_proj`, `mla.q_b_proj`, `mamba.out_proj`). |

### Losslessness & verification

* Escaped weights (`~0.02%` of expert weights, `~0.0045%` of embeddings — values below `2^-15` of their 64-weight tile maximum) are stored in a per-row CSR list and added back as `a * (true - clamped)` in FP32 before rounding (or written bit-for-bit on unpack/gather).
* On real layers (1, 27, 51 `w13`, `w2`, `w13-interleaved` in `logs/eka_plugin_unit_run1.log`), unpacked weights matched original BF16 bit-for-bit (`9/9` checks) and routed matmuls matched cuBLAS BF16 on `99.9995%–99.9999%` of outputs with equal max error against FP32.
* Teacher-forced top-1 token agreement at 3K/10K/64K is `0.9755–0.9775`, matching stock vLLM's own self-agreement floor (`0.9778–0.9786`, where greedy decode and single-pass prefill differ slightly by kernel summation order).

## Install & Usage

Requires **vLLM 0.31.0** with Soket's EKA hotpatch installed (`hotpatch_vllm.py`) on NVIDIA H100 (`sm_90a`).

```bash
CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST="9.0a" pip install --no-build-isolation .
```

If CUDA build tools are skipped (`EKA_FAST_NO_BUILD=1`), the shipped `csrc/*.cu` kernels JIT-compile on first load.

```bash
vllm serve <EKA-1-dir> \
  --trust-remote-code \
  --dtype bfloat16 \
  --additional-config '{"eka_fast": true}'
```
