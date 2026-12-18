# EKA-1 BF16 at batch 100 on one H100: baseline, profile, fusions, DF11, vLLM plugin

Work log, 2026-12-16 to 2026-12-17. Scope: **pure BF16** serving of Soket EKA-1 at Soket's throughput setting,
100 requests at once. This is separate from the batch-1 W8 CUDA-graph engine ("Stage 2.5", 2.505 ms/token at
batch 1), which supports one request only and was not used here.

## 1. Setup (the same for every number below unless stated)

| Item | Value |
|---|---|
| Model | soketlabs/EKA-1 (26.3B total / 3.6B active; 52 layers = 23 Mamba-2 + 23 latent MoE + 6 MLA; 128 experts, top-6, latent 1344, expert FFN 1856, 2 shared experts; 256K vocab) |
| Engine | vLLM 0.31.0 + Soket's official hotpatch (`vllm_patch/`), BF16, default CUDA graphs, no MTP |
| GPU | one Modal H100 80GB HBM3 (measured read bandwidth 3.0–3.1 TB/s; varies per card) |
| Load | `vllm bench serve`, dataset `speed_bench`, subset `throughput_1k` (≈1,193-token chat prompts), 100 requests at t=0 (`--request-rate inf`), `--ignore-eos`, 3,072 or 10,240 output tokens each |
| Server flags | `--max-model-len 12288 --max-num-seqs 128 --gpu-memory-utilization 0.90 --seed 0` |
| Correctness metric | teacher-forced top-1 agreement: each variant scores the stock model's greedy tokens (32 prompts × 200 tokens = 6,400 positions); fraction where stock's token is the variant's top-1. **Noise floor: stock vs itself = 0.978–0.980** (prefill scoring and decode use different kernels) |

Soket's reference numbers (technical report): vLLM TPOT 24.3 ms at 1K and 23.0 ms at 7K generated; 3,087 tok/s at
64K generated **without MTP** (no speculative decoding in §6.5; the official patch has no MTP). Their SGLang curve
in Figure 2 is inconsistent with 100 concurrent requests: by Little's law only ≈31 were decoding at once.

## 2. Stock BF16 baseline (10,240 tokens per request)

`logs/eka_long_gen_run2.log`, script `scripts/eka_long_gen.py`

* **4,695.75 tok/s output, mean TPOT 21.03 ms**, peak 5,112 tok/s, mean TTFT 2.63 s, 218 s total.
* Per 1K stretch: 20.78 ms (0–1K, 4,258 tok/s incl. prefill ramp), 20.52 (1–2K, 4,800), … 21.61 ms (9–10K, 4,574).
* vs Soket's vLLM: 8–15% faster per token (21.0 vs 24.3 / 23.0 ms). Causes are not isolated (vLLM version,
  checkpoint, prompts, max-model-len).
* Memory: weights 47.29 GiB, KV 21.11 GiB = 2,698,444 tokens. At 64K only ~80 sequences fit at 0.90 (vLLM would
  admit all 100, then evict and recompute).
* **No queueing**: all 100 requests decoded in every 10 s window; 0 waiting, 0 preemptions; KV use peaked at 33%.
  The only wait is prefill (119K prompt tokens in 8,192-token chunks).

## 3. Profile of stock vLLM (Nsight Systems, CUDA-graph node level)

`logs/eka_profile_b100_run2.log`, script `scripts/eka_profile_b100.py`. nsys overhead ≈ 0 (4,679 vs 4,696 tok/s).

* GPU busy 99.1% of each step, idle 0.18 ms/step: CPU, scheduling and graph launch are not bottlenecks.
  vLLM captures FULL decode graphs (plus piecewise ones for mixed batches).
* ≈920 kernel launches per decode step.

| Part (ms per 20.5 ms step) | pos 1K | pos 9.5K | Bytes / step | Achieved | Headroom |
|---|---|---|---|---|---|
| MoE expert matmuls (`fused_moe`, 2 per layer, tuned config E=128,N=1856) | **13.60** | 13.56 | 44.1 GB (all 128 experts touched) | ~3.2 TB/s ≈ peak | ~0 |
| Dense matmuls (Mamba in/out, shared experts, latent projections, MLA) | 2.33 | 2.35 | 3.7 GB | ~1.6 TB/s | ~1.1 ms |
| lm_head | 0.49 | 0.49 | 1.38 GB | 2.8 TB/s | small |
| Mamba state update | 1.62 | 1.63 | 4.8 GB (BF16 state, read + write) | ~3.0 TB/s | ~0 |
| Glue kernels (~480 launches: bool fills, int adds, copies, norms) | 1.56 | 1.57 | tiny | launch-bound | ~0.7 ms |
| MoE routing (torch topk + sort + align + FP32 SIMT router matmul) | ~0.8 | ~0.8 | tiny | | ~0.5 ms |
| MLA attention (FA3-based `FLASH_ATTN_MLA`) | 0.55 | **1.88** | 0.9 → 4.1 GB KV | ~2.1 TB/s | grows with context |
| Sampler (Gumbel over 256K vocab) | 0.14 | 0.14 | | | small |

Key point: at batch 100 almost every expert is selected each step, so the MoE reads all 44 GB per step at ~96%
of the HBM peak. Kernel tuning cannot shrink that; only fewer bytes per weight or more tokens per weight read can.

## 4. BF16 vs FP32 audit (what the stock run actually uses)

`logs/eka_dtype_audit_run3.log`, script `scripts/eka_dtype_audit.py`

* Stored: 47.13 GiB BF16, 0.03 GiB FP32 (router gate weight 128×2688, correction bias, Mamba `A`).
  `D` and `dt_bias` are BF16 (upcast in-kernel). KV cache BF16 (320 values/token/MLA layer). **Mamba SSM state BF16**
  (64×64×128 per layer per sequence) and conv state BF16. Nothing below BF16.
* Computed in FP32: router (input cast + FP32 SIMT sgemm, TF32 off; sigmoid/bias/top-k), all RMSNorms (111 per step),
  Mamba gated norm, Mamba scan/conv internals, matmul accumulators, attention softmax/LSE, logits→sampler copy.
* Cost of all FP32 work ≈ 1.2 ms per step (~6%), almost all in tiny kernels.

## 5. Fusions on the vLLM model file (BF16 maths unchanged)

Code: `scripts/eka_fused/eka_v1.py` (now `eka_vllm_fast/eka_vllm_fast/model.py`). vLLM's generic MoE runner is
bypassed for EKA's latent MoE block:

1. **One input matmul** `x @ [fc1_latent | shared gate_up | (router)]ᵀ` (was 2–3 matmuls).
2. **One output matmul** `[norm(routed) | act(shared)] @ [fc2_latent | shared down]ᵀ`, K-concatenated, so routed +
   shared come out already summed (was 2 matmuls + add).
3. **Fused router**: vLLM's `topk_sigmoid` kernel (sigmoid + FP32 bias + top-6 + renorm + ×2.5) instead of torch
   topk/sort/gather chain.
4. **Direct expert kernels** with the router weight applied in the activation (Megatron weighted SwiGLU, same
   roundings as Soket's patch); removes the runner's ~260 glue launches per step.
5. **BF16 router** (option): router rows inside the merged BF16 matmul; correction bias stays FP32.
6. FlashMLA backend: **not possible** — FlashMLA supports only 512+64 latent heads (DeepSeek); EKA's are 256+64.

A/B at 3,072 tokens, one container (`logs/eka_fuse_ab_run3.log`):

| Variant | ms/token | tok/s | vs stock | teacher-forced |
|---|---|---|---|---|
| V0 stock | 20.67 | 4,734 | — | 0.9786 |
| V1 fused MoE block | 19.64 | 4,990 | +5.3% | 0.9767 |
| V2 V1 + BF16 router | 19.40 | 5,053 | +6.6% | 0.9752 |

## 6. DF11-style lossless expert compression

### 6.1 Exponent analysis (all 47 GB of weights)
`logs/eka_df11_run1.log`, script `scripts/eka_df11_analysis.py`

A BF16 weight = sign (1) + exponent (8) + mantissa (7). Sign + mantissa are incompressible (entropy 7.97 bits);
the exponent carries only ~2.6 bits of information.

| Group | Weights | H(exp) | Huffman (DFloat11) | 16-bit entropy bound | Block scheme k=4, 64-weight runs |
|---|---|---|---|---|---|
| Routed experts | 22.99 G | 2.560 | **10.61 bits** | 10.48 | **12.13 bits** (escapes 0.028%) |
| Non-expert BF16 | 3.31 G | 3.157 | 11.19 | 11.09 | 12.22 (escapes 0.30%) |
| Whole model | 26.30 G | 2.685 | 10.71 | 10.61 | 12.15 |

Block scheme chosen for the GPU: per run of 64 weights along K, one base exponent (= max − 15); each weight stores
sign+mantissa (8 bits) + a 4-bit exponent offset → **12.1 bits/weight, 76% of BF16**. Weights more than 15
exponents below their run's maximum ("escapes") are kept in a side list.

### 6.2 Decode-in-matmul kernels (128 experts of one real layer, 16 activation rows each)

| Version | Gate/up (w13) | Down (w2) | Notes |
|---|---|---|---|
| Triton v1 (`eka_df11_analysis.py`) | 1.29× slower than BF16 | 1.32× slower | nibble interleave buggy (outputs wrong) |
| Triton v2 (`eka_df11_bench2.py`) | 1.11× slower | 1.18× slower | bit-exact; decode-bound (one weight per 32-bit op) |
| **CUDA v3** (`eka_df11_cuda.py`) | **0.369 ms vs cuBLAS 0.465 (0.79×)** | **0.194 vs 0.233 (0.83×)** | bit-exact vs BF16 kernel and cuBLAS |

v3 design: weights pre-permuted offline into the exact `mma.sync m16n8k16` B-fragment order (each lane: one 16-byte
sign|mantissa load + one 8-byte nibble load per 64-wide tile, no shuffles); `prmt` decodes 2 weights per 32-bit op;
activations staged once per block in shared memory; next tile prefetched while the current one is decoded.
Effective 3.3–3.5 TB/s in BF16 terms (above the card's 3.1 TB/s read limit); packed stream at ~84% of the limit
(ideal for 12.1 bits would be 0.76× of BF16 time).

### 6.3 Integration into vLLM serving
* Routed kernel: one block = one expert's 16 sorted (token, k) rows from `moe_align_block_size`; rows gathered into
  shared memory, results scattered back; CUDA-graph safe.
* Packing after vLLM's post-load processing (hook), BF16 expert copies freed: **10.8 GiB freed → KV cache +40%**
  (2.70 M → 3.78 M tokens).
* **Prefill fix**: batches > 512 tokens unpack the experts once into BF16 scratch and use vLLM's Triton MoE
  (the 16-row kernel re-read weights per block: TTFT had risen 1.3 s → 2.7 s; after the fix 1.4–1.5 s).
* **Exact escapes**: per-row list (column, true value, clamped value; 4.94 M escapes, ~30 MB). The matmul kernels add
  `a·true − a·clamped` in FP32 before rounding; unpack writes the true values. Escape rates vary by matrix: ~0.004%
  typically, 0.13% (layer 1 down) and 0.05% (layer 51 down).
* Unit test on layers 1, 27, 51 (`eka_plugin_test.py::unit_main`, `logs/eka_plugin_unit_run1.log`): **unpacked weights
  equal the original BF16 bit for bit** (9/9 matrices, incl. interleaved layout); routed matmul identical to cuBLAS
  BF16 on 99.9995–99.9999% of outputs (rest: last-bit FP32 summation-order differences; max error vs FP32 reference
  equal to cuBLAS's). Without the escape list, 13K–401K weights per matrix were wrong.

### 6.4 DF11 A/B results
3,072 tokens (`logs/eka_fuse_ab_run3.log`):

| Variant | ms/token | tok/s | vs stock | teacher-forced |
|---|---|---|---|---|
| V4 fused + DF11 (16-row blocks) | **17.57** | **5,415** | **+17.7%** | 0.9773 |
| V5 fused + DF11 (32-row blocks) | 20.04 | 4,784 | +3.1% | 0.9747 |

10,240 tokens (`logs/eka_fuse_ab_10k_run1.log`):

| Position | V0 stock | V6 fused + BF16 router + DF11 + prefill fix | V7 = V6 + fused activation epilogue |
|---|---|---|---|
| 0–1K | 21.02 ms (4,457 tok/s) | 17.57 (5,231) | 17.42 (5,290) |
| 1–2K | 20.80 (4,741) | 17.21 (5,726) | 17.06 (5,780) |
| 4–5K | 21.14 (4,663) | 17.62 (5,591) | 17.48 (5,640) |
| 9–10K | 21.87 (4,520) | 18.29 (5,401) | 18.19 (5,434) |
| **Whole run** | **4,667 tok/s, 21.29 ms** | **5,592 tok/s, 17.73 ms (+20.1%)** | 5,631, 17.61 (+20.9%) |
| TTFT | 1.32 s | 1.47 s | 1.41 s |
| Teacher-forced | 0.9781 | 0.9755 | **0.9702 (unexplained drop)** |

V7 (SiLU·up·router-weight computed in the gate/up kernel's epilogue, gate/up rows interleaved) gains only 0.7% and
lowers agreement; it stays off (`eka_small_fuse`) until investigated (suspect: `expf` vs Triton's fast exp).

## 7. Profile after fusions + DF11 (V6, position 1K)

`logs/eka_profile_b100_fused_run1.log`: **17.34 ms/step**, ≈590 launches/step (was 920), idle 0.24 ms.

| Part | ms/step | Note |
|---|---|---|
| DF11 MoE kernel (`moe_df11`, 46 calls) | 11.31 | 33.4 GB at ~2.95 TB/s |
| Dense matmuls | 2.51 | byte floor ~1.7 ms (5.1 GB incl. lm_head) → ~0.8 ms gap |
| Mamba state update | 1.64 | at roofline |
| Attention | 0.56 | grows with context (1.9 ms at 9.5K in stock) |
| Glue / norms | 0.50 | was 1.56 |
| Routing + align + sum + activation | ~0.29 | was ~0.8 |
| Sampler | 0.13 | |
| Mamba conv update | 0.12 | |
| Prefix-cache Mamba copy kernels | 0.09 | `precopy/postprocess_mamba_align` |

## 8. vLLM plugin `eka-vllm-fast` 0.1.0

Folder: `eka_vllm_fast/` (not committed, not published).

```
pyproject.toml          entry point vllm.general_plugins: eka_fast = eka_vllm_fast:register
setup.py                builds eka_vllm_fast._C (CUDA kernels) at pip install; JIT fallback from shipped csrc/
eka_vllm_fast/__init__.py   register(): ModelRegistry.register_model("EkaV1ForCausalLM", "eka_vllm_fast.model:EkaV1ForCausalLM")
eka_vllm_fast/model.py      fused EKA model (stock path when all settings are off)
eka_vllm_fast/df11.py       packing (+ exact escape lists), kernel loader
eka_vllm_fast/csrc/df11.cu, bindings.cpp   routed DF11 matmul, fused-activation variant, unpack + escape fix-up
README.md
```

Install inside vLLM 0.31.0 with Soket's hotpatch: `CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0 pip install --no-build-isolation .`
Use: `vllm serve <EKA-1> --trust-remote-code --dtype bfloat16 --additional-config '{"eka_fast": true}'`
Settings (`--additional-config` keys or `EKA_*` env): `eka_fast` (= `eka_fuse_moe` + `eka_bf16_router` + `eka_df11`),
`eka_df11_prefill_m` (512), `eka_small_fuse` (experimental), `eka_df11_mt`, `eka_df11_warps`.
`--additional-config` is part of vLLM's compile-cache hash, so switching settings never reuses a stale graph.

Serving test, lossless version (`logs/eka_plugin_test_run5.log`), 3,072 tokens:

| `vllm serve` | tok/s | ms/token | TTFT | KV cache | teacher-forced |
|---|---|---|---|---|---|
| plugin, no config | 4,763 | 20.54 | 1.30 s | 2.70 M tokens | 0.9778 |
| `{"eka_fast": true}` (exact escapes) | **5,607** | **17.35 (+18.4%)** | 1.40 s | **3.78 M** | 0.9758 |

Constraints: needs vLLM 0.31.0 + Soket hotpatch (its MoE-config and Mamba-kernel changes are used); built/tested
for H100 (sm_90) only; uses vLLM internals (`dispatch_fused_moe_kernel`, `moe_align_block_size`, `topk_sigmoid`)
and wraps `process_weights_after_loading` (falls back to packing at first forward).

## 9. Things tried that did not help / caveats

* FlashMLA backend: unsupported head size (EKA latent 256+64).
* DF11 with 32-row blocks (V5): slower (17.6 → 20.0 ms); 16-row blocks are right for ~5 tokens per expert.
* Triton DF11 kernels: always slower than BF16; only hand-written CUDA hides the decode.
* Stock router `torch.topk(sorted=True)` launched a bitonic sort per layer; replaced.
* vLLM compile cache keyed without env flags → stale graph crash (V2's first run); fixed by per-variant cache dirs
  in scripts and by `--additional-config` in the plugin.
* Agreement gap vs stock (~0.2–0.3 points) comes from rounding-order changes (merged output matmul rounds once
  instead of three times, fused top-k tie order, BF16 router), not from DF11, which is lossless.
* Not all numbers are from the same card: compare within one container only (H100 bandwidth varies 3.0–4.1 TB/s).

## 10. Open items and estimates

| Item | Expected gain | Effort / risk |
|---|---|---|
| DF11 for dense matmuls (M=100 dense kernel) + closing their efficiency gap | ~0.4 ms (bytes) + up to ~0.8 ms (gap) | new kernel; K up to 4096 needs K-chunked A staging |
| DF11 MoE kernel tuning (84% → ~95% of read limit) | ~0.5–0.8 ms | kernel work |
| 64K-generation run (Soket's headline setting) | the +40% KV capacity should let all 100 fit without eviction; projected ≈3,500 stock → ≈4,300+ tok/s, before FP8 KV | one long run (~25 min) |
| FP8 KV cache for long context | attention bytes halved (~4 ms/step at 64K) | not BF16 KV; MLA backend support to check |
| MTP speculative decoding | ~1.5× (only multiplier left) | needs MTP port incl. Mamba state rollback; acceptance unknown |
| V7 agreement drop | +0.7% if fixed | check `expf` vs fast exp |
| Small items: sampler fusion, Mamba conv into scan, prefix-cache copies, overlapped launches (PDL) | ~0.3–0.5 ms total | invasive for ~2% |
| Other GPUs (RTX PRO 6000 sm_120, B200 sm_100) | — | rebuild + test kernels |

Byte floor at 1K for the current design: ≈ (33.4 GB experts + 5.1 GB dense + 4.8 GB Mamba state + KV) / 3.2 TB/s
≈ 13.8 ms → ≈7,200 tok/s ceiling without MTP; with dense DF11 ≈ 13.4 ms.

## 11. File index

| Path | What |
|---|---|
| `scripts/eka_long_gen.py` | stock 10K baseline via `vllm bench serve` |
| `scripts/eka_profile_b100.py` | Nsight + /metrics profiler (`::main` stock, `::fused` fused+DF11) |
| `scripts/eka_dtype_audit.py` | BF16/FP32 audit |
| `scripts/eka_fuse_probe.py` | source dump + eager torch profile |
| `scripts/eka_df11_analysis.py`, `eka_df11_bench2.py`, `eka_df11_cuda.py` | DF11 analysis and kernel benchmarks |
| `scripts/eka_fused/` | fused model + DF11 kernels used by the A/B scripts |
| `scripts/eka_fuse_ab.py` | multi-variant A/B (`--names`, `--gen`) |
| `scripts/eka_plugin_test.py` | plugin build + serving A/B (`::main`) + losslessness unit test (`::unit_main`) |
| `eka_vllm_fast/` | the plugin |
| `logs/` | all run logs named above (contain the Modal workspace name in URLs: scrub before sharing) |
