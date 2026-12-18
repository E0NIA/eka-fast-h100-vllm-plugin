"""eka_small_bench.py -- Diagnose V7 moe_df11_mm_act, benchmark embed_tokens DF11 gather &
vectorized CUDA causal_conv1d_update, and inspect v1 worker mamba_utils / gumbel kernels.
Run: modal run scripts/eka_small_bench.py::main
"""
import os
import subprocess
import sys
import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = ("https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
              "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl")
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"
HERE = os.path.dirname(os.path.abspath(__file__))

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
         .run_commands("cd /root/eka_vllm_fast && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0 pip install --no-build-isolation . && cd /"))

app = modal.App("eka1-small-bench")

CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

// Row-wise DF11 gather kernel for embed_tokens:
// Each row has K/64 = G64 blocks (e.g., 2688/64 = 42).
// SM: [N, K] uint8 (sign<<7 | mant7)
// OFF: [N, K/2] uint8 (4-bit nibbles, lo = even k, hi = odd k)
// BASE: [N, K/64] uint8
// Escapes per row overwrite true BF16 bit-for-bit!
__global__ void embed_df11_gather_k(
    const int64_t* __restrict__ ids,
    const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE,
    const int* __restrict__ esc_ptr, const int16_t* __restrict__ esc_k, const __nv_bfloat16* __restrict__ esc_val,
    __nv_bfloat16* __restrict__ out, int K) {
  const int m = blockIdx.x;
  const int64_t row = ids[m];
  const int K2 = K >> 1, G64 = K >> 6;
  const uint8_t* sm_r = SM + (size_t)row * K;
  const uint8_t* off_r = OFF + (size_t)row * K2;
  const uint8_t* base_r = BASE + (size_t)row * G64;
  __nv_bfloat16* dst = out + (size_t)m * K;

  for (int pair = threadIdx.x; pair < K2; pair += blockDim.x) {
    int k0 = pair * 2;
    uint32_t b = (uint32_t)base_r[k0 >> 6];
    uint16_t sm2 = *(const uint16_t*)(sm_r + k0);
    uint8_t ob = off_r[pair];
    uint32_t s0 = sm2 & 0xFFu, s1 = (sm2 >> 8) & 0xFFu;
    uint16_t w0 = (uint16_t)(((s0 & 0x80u) << 8) | ((b + (ob & 0x0Fu)) << 7) | (s0 & 0x7Fu));
    uint16_t w1 = (uint16_t)(((s1 & 0x80u) << 8) | ((b + (ob >> 4)) << 7) | (s1 & 0x7Fu));
    uint32_t packed = (uint32_t)w0 | ((uint32_t)w1 << 16);
    *(uint32_t*)(dst + k0) = packed;
  }
  if (esc_ptr != nullptr) {
    __syncthreads();
    const int i0 = esc_ptr[row], i1 = esc_ptr[row + 1];
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
      dst[esc_k[i]] = esc_val[i];
    }
  }
}

void embed_df11_gather(torch::Tensor ids, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                       torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val,
                       torch::Tensor out, int64_t K) {
  int M = (int)ids.size(0);
  if (M == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  embed_df11_gather_k<<<M, 256, 0, stream>>>(
      ids.data_ptr<int64_t>(), SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(), BASE.data_ptr<uint8_t>(),
      esc_ptr.numel() > 0 ? esc_ptr.data_ptr<int>() : nullptr,
      esc_k.numel() > 0 ? (const int16_t*)esc_k.data_ptr() : nullptr,
      esc_val.numel() > 0 ? (const __nv_bfloat16*)esc_val.data_ptr() : nullptr,
      (__nv_bfloat16*)out.data_ptr(), (int)K);
}

// Vectorized CUDA causal_conv1d_update (width=4, state_stride_d=stride(1), state_stride_t=stride(2), or contiguous along D!)
// When conv_state is [num_slots, width-1, dim] contiguous along dim (i.e. conv_state.stride(-1) == D? No, vLLM conv_state is [S, D, 3] with stride(1)=1, stride(2)=D -> contiguous along D! Check strides at runtime).
__global__ void conv1d_update_k(
    const __nv_bfloat16* __restrict__ x,      // [B, D] (contiguous row stride x_s0)
    __nv_bfloat16* __restrict__ state,        // [S, 3, D] (slot_stride, d_stride=1, t_stride=D) OR general
    const int32_t* __restrict__ indices,      // [B]
    const __nv_bfloat16* __restrict__ weight, // [D, 4] (contiguous along W=4)
    const __nv_bfloat16* __restrict__ bias,   // [D] or nullptr
    __nv_bfloat16* __restrict__ out,          // [B, D]
    int B, int D, int x_s0, int out_s0,
    int st_s0, int st_s1, int st_s2,          // strides of state[slot, d, t]
    int w_s0, bool silu_act) {
  // Each block handles one batch row b and chunks of D (vectorized by 4 when st_s1 == 1!)
  const int b = blockIdx.y;
  const int d = (blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= B || d >= D) return;
  const int slot = indices[b];
  if (slot < 0) return;

  __nv_bfloat16* st_d = state + (size_t)slot * st_s0 + (size_t)d * st_s1;
  __nv_bfloat16 s0 = st_d[0];
  __nv_bfloat16 s1 = st_d[st_s2];
  __nv_bfloat16 s2 = st_d[2 * st_s2];
  __nv_bfloat16 x0 = x[(size_t)b * x_s0 + d];

  st_d[0] = s1;
  st_d[st_s2] = s2;
  st_d[2 * st_s2] = x0;

  const __nv_bfloat16* w = weight + (size_t)d * w_s0;
  float acc = bias ? __bfloat162float(bias[d]) : 0.0f;
  acc = fmaf(__bfloat162float(s0), __bfloat162float(w[0]), acc);
  acc = fmaf(__bfloat162float(s1), __bfloat162float(w[1]), acc);
  acc = fmaf(__bfloat162float(s2), __bfloat162float(w[2]), acc);
  acc = fmaf(__bfloat162float(x0), __bfloat162float(w[3]), acc);
  if (silu_act) {
    acc = acc / (1.0f + __expf(-acc));
  }
  out[(size_t)b * out_s0 + d] = __float2bfloat16_rn(acc);
}

// Fast vectorized path for when st_s1 == 1 (i.e. conv_state is [S, 3, D] transposed to [S, D, 3]), w is transposed or [4, D]
// Also test reading 8 bf16 (uint4) per thread!
__global__ void conv1d_update_vec8_k(
    const __nv_bfloat16* __restrict__ x,      // [B, D]
    __nv_bfloat16* __restrict__ state,        // [S, 3, D]
    const int32_t* __restrict__ indices,      // [B]
    const __nv_bfloat16* __restrict__ weightT,// [4, D] (contiguous along D!)
    const __nv_bfloat16* __restrict__ bias,   // [D] or nullptr
    __nv_bfloat16* __restrict__ out,          // [B, D]
    int B, int D, int x_s0, int out_s0, int st_s0, int st_s2, bool silu_act) {
  const int b = blockIdx.y;
  const int d8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  if (b >= B || d8 >= D) return;
  const int slot = indices[b];
  if (slot < 0) return;

  __nv_bfloat16* st = state + (size_t)slot * st_s0 + d8;
  uint4 u0 = *(const uint4*)(st);
  uint4 u1 = *(const uint4*)(st + st_s2);
  uint4 u2 = *(const uint4*)(st + 2 * st_s2);
  uint4 ux = *(const uint4*)(x + (size_t)b * x_s0 + d8);

  *(uint4*)(st) = u1;
  *(uint4*)(st + st_s2) = u2;
  *(uint4*)(st + 2 * st_s2) = ux;

  uint4 w0 = *(const uint4*)(weightT + d8);
  uint4 w1 = *(const uint4*)(weightT + D + d8);
  uint4 w2 = *(const uint4*)(weightT + 2 * D + d8);
  uint4 w3 = *(const uint4*)(weightT + 3 * D + d8);
  uint4 bi = bias ? *(const uint4*)(bias + d8) : make_uint4(0, 0, 0, 0);

  const __nv_bfloat162* s0p = (const __nv_bfloat162*)&u0;
  const __nv_bfloat162* s1p = (const __nv_bfloat162*)&u1;
  const __nv_bfloat162* s2p = (const __nv_bfloat162*)&u2;
  const __nv_bfloat162* xp  = (const __nv_bfloat162*)&ux;
  const __nv_bfloat162* w0p = (const __nv_bfloat162*)&w0;
  const __nv_bfloat162* w1p = (const __nv_bfloat162*)&w1;
  const __nv_bfloat162* w2p = (const __nv_bfloat162*)&w2;
  const __nv_bfloat162* w3p = (const __nv_bfloat162*)&w3;
  const __nv_bfloat162* bp  = (const __nv_bfloat162*)&bi;

  uint4 res;
  __nv_bfloat162* rp = (__nv_bfloat162*)&res;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = bias ? __bfloat1622float2(bp[i]) : make_float2(0.f, 0.f);
    float2 f0 = __bfloat1622float2(s0p[i]), wt0 = __bfloat1622float2(w0p[i]);
    float2 f1 = __bfloat1622float2(s1p[i]), wt1 = __bfloat1622float2(w1p[i]);
    float2 f2 = __bfloat1622float2(s2p[i]), wt2 = __bfloat1622float2(w2p[i]);
    float2 fx = __bfloat1622float2(xp[i]),  wt3 = __bfloat1622float2(w3p[i]);
    a.x = fmaf(f0.x, wt0.x, a.x); a.y = fmaf(f0.y, wt0.y, a.y);
    a.x = fmaf(f1.x, wt1.x, a.x); a.y = fmaf(f1.y, wt1.y, a.y);
    a.x = fmaf(f2.x, wt2.x, a.x); a.y = fmaf(f2.y, wt2.y, a.y);
    a.x = fmaf(fx.x, wt3.x, a.x); a.y = fmaf(fx.y, wt3.y, a.y);
    if (silu_act) {
      a.x = a.x / (1.0f + __expf(-a.x));
      a.y = a.y / (1.0f + __expf(-a.y));
    }
    rp[i] = __floats2bfloat162_rn(a.x, a.y);
  }
  *(uint4*)(out + (size_t)b * out_s0 + d8) = res;
}

void cuda_conv1d_update(torch::Tensor x, torch::Tensor state, torch::Tensor indices,
                        torch::Tensor weight, torch::Tensor weightT, torch::Tensor bias,
                        torch::Tensor out, bool vec8) {
  int B = (int)x.size(0), D = (int)x.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  if (vec8 && state.stride(1) == 1 && (D % 8 == 0)) {
    int bx = (D / 8 + 127) / 128;
    dim3 grid(bx, B);
    conv1d_update_vec8_k<<<grid, 128, 0, stream>>>(
        (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)state.data_ptr(),
        indices.data_ptr<int32_t>(), (const __nv_bfloat16*)weightT.data_ptr(),
        bias.numel() > 0 ? (const __nv_bfloat16*)bias.data_ptr() : nullptr,
        (__nv_bfloat16*)out.data_ptr(), B, D, (int)x.stride(0), (int)out.stride(0),
        (int)state.stride(0), (int)state.stride(2), true);
  } else {
    dim3 grid((D + 255) / 256, B);
    conv1d_update_k<<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)state.data_ptr(),
        indices.data_ptr<int32_t>(), (const __nv_bfloat16*)weight.data_ptr(),
        bias.numel() > 0 ? (const __nv_bfloat16*)bias.data_ptr() : nullptr,
        (__nv_bfloat16*)out.data_ptr(), B, D, (int)x.stride(0), (int)out.stride(0),
        (int)state.stride(0), (int)state.stride(1), (int)state.stride(2),
        (int)weight.stride(0), true);
  }
}
'''

CPP_SRC = """
void embed_df11_gather(torch::Tensor ids, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                       torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val,
                       torch::Tensor out, int64_t K);
void cuda_conv1d_update(torch::Tensor x, torch::Tensor state, torch::Tensor indices,
                        torch::Tensor weight, torch::Tensor weightT, torch::Tensor bias,
                        torch::Tensor out, bool vec8);
"""

@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1200, memory=131072)
def run():
    import glob, inspect
    print("container started", flush=True)
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline
    import eka_vllm_fast
    from eka_vllm_fast import df11, _C
    from eka_vllm_fast.model import _eka_silu_mul_weight_kernel

    VOL.reload()
    ext = load_inline("eka_small_ext", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["embed_df11_gather", "cuda_conv1d_update"],
                      extra_cuda_cflags=["-O3"], verbose=False)

    where = {}
    for f in sorted(glob.glob("/vol/repo/*.safetensors")):
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                where[k] = f
    def load(k):
        with safe_open(where[k], framework="pt", device="cuda") as sf:
            return sf.get_tensor(k)

    def bench_fn(fn, it=200, warm=40):
        for _ in range(warm): fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(it): fn()
        en.record(); torch.cuda.synchronize()
        return st.elapsed_time(en) / it

    # --- 1. Diagnose V7 moe_df11_mm_act ---
    print("\n=== 1. V7 moe_df11_mm_act vs V6 (moe_df11_mm + _eka_silu_mul_weight_kernel) ===", flush=True)
    L = 1
    E, H, I = 128, 2688, 1856
    exp_keys = [k for k in where if f"layers.{L}." in k and "experts" in k]
    print("sample expert keys:", sorted(exp_keys)[:4], flush=True)
    def get_exp_w13(e):
        # Try common Megatron/HF names
        cands = [
            (f"model.decoder.layers.{L}.mlp.experts.linear_fc1.gate_proj.weight{e}",
             f"model.decoder.layers.{L}.mlp.experts.linear_fc1.up_proj.weight{e}"),
            (f"model.decoder.layers.{L}.mlp.experts.gate_proj.weight{e}",
             f"model.decoder.layers.{L}.mlp.experts.up_proj.weight{e}"),
            (f"model.decoder.layers.{L}.mlp.experts.{e}.linear_fc1.gate_proj.weight",
             f"model.decoder.layers.{L}.mlp.experts.{e}.linear_fc1.up_proj.weight"),
            (f"model.decoder.layers.{L}.mlp.experts.linear_fc1.weight{e}", None),
        ]
        for kg, ku in cands:
            if kg in where:
                if ku is None:
                    return load(kg) # [2I, H] or [I*2, H]
                return torch.cat([load(kg), load(ku)], 0)
        raise KeyError(f"expert {e} not found in {sorted(exp_keys)[:6]}")
    w13 = torch.stack([get_exp_w13(e) for e in range(E)]).contiguous()  # [E, 2I, H_exp]
    H = int(w13.size(2))
    I = int(w13.size(1) // 2)
    print("w13 shape:", tuple(w13.shape), "-> H_exp=", H, "I=", I, flush=True)
    wg = w13[:, :I, :]
    wu = w13[:, I:, :]
    w13_inter = torch.empty_like(w13)
    w13_inter[:, 0::2, :] = wg
    w13_inter[:, 1::2, :] = wu

    def unpack_enc(res):
        sm, of, bs, esc = res
        if isinstance(esc, dict):
            return sm, of, bs, esc["ptr"], esc["k"], esc["val"], esc["clamp"]
        return sm, of, bs, esc[0], esc[1], esc[2], esc[3]
    sm6, of6, bs6, e6p, e6k, e6v, e6c = unpack_enc(df11.encode(w13, chunk=16))
    sm7, of7, bs7, e7p, e7k, e7v, e7c = unpack_enc(df11.encode(w13_inter, chunk=16))

    torch.manual_seed(0)
    M_tok, topk = 100, 6
    x = (torch.randn(M_tok, H, dtype=torch.bfloat16, device="cuda") * 0.5)
    # Build realistic sorted routing
    eid = torch.randint(0, E, (M_tok * topk,), device="cuda", dtype=torch.int32)
    order = torch.argsort(eid)
    sorted_tids = torch.arange(M_tok * topk, device="cuda", dtype=torch.int32)[order]
    topk_w = torch.rand(M_tok * topk, device="cuda", dtype=torch.float32) * 0.5
    cnt = torch.bincount(eid, minlength=E)
    # chunk=16 align
    pad_cnt = ((cnt + 15) // 16) * 16
    num_blocks = int(pad_cnt.sum() // 16)
    # create sorted_tids padded
    num_valid = M_tok * topk
    sids = torch.full((num_blocks * 16,), num_valid, device="cuda", dtype=torch.int32)
    ex_ids = torch.empty((num_blocks,), device="cuda", dtype=torch.int32)
    cur_t, cur_b = 0, 0
    for e in range(E):
        c = int(cnt[e])
        nb = (c + 15) // 16
        if nb > 0:
            sids[cur_b * 16 : cur_b * 16 + c] = sorted_tids[cur_t : cur_t + c]
            ex_ids[cur_b : cur_b + nb] = e
            cur_t += c
            cur_b += nb

    # Reference cuBLAS per expert
    ref_v6 = torch.empty(num_valid, I, dtype=torch.bfloat16, device="cuda")
    mm6 = torch.empty(num_valid, 2 * I, dtype=torch.bfloat16, device="cuda")
    cur_t = 0
    for e in range(E):
        c = int(cnt[e])
        if c > 0:
            tids = sorted_tids[cur_t : cur_t + c]
            xe = x[tids // topk]
            mm6[tids] = F.linear(xe, w13[e])
            cur_t += c
    # Run V6 Triton silu_mul_weight
    v6_mid = torch.empty(num_valid, 2 * I, dtype=torch.bfloat16, device="cuda")
    v6_out = torch.empty(num_valid, I, dtype=torch.bfloat16, device="cuda")
    v7_out = torch.empty(num_valid, I, dtype=torch.bfloat16, device="cuda")
    ntpp = torch.tensor([num_blocks * 16], device="cuda", dtype=torch.int32)
    _C.moe_df11_mm(x, topk, sids, ex_ids, ntpp, num_valid, sm6, of6, bs6, v6_mid, 2 * I, H, 1, 4, e6p, e6k, e6v, e6c)
    grid = (num_valid, (I + 255) // 256)
    _eka_silu_mul_weight_kernel[grid](v6_mid, topk_w, v6_out, I, BLOCK=256)
    _eka_silu_mul_weight_kernel[grid](mm6, topk_w, ref_v6, I, BLOCK=256)
    _C.moe_df11_mm_act(x, topk, sids, ex_ids, ntpp, num_valid, sm7, of7, bs7, v7_out, 2 * I, H, topk_w, e7p, e7k, e7v, e7c)
    torch.cuda.synchronize()
    print("V6 vs cuBLAS_ref: eq=%.4f%% max_err=%.5f" % (100 * float((v6_out == ref_v6).float().mean()), float((v6_out - ref_v6).abs().max())), flush=True)
    print("V7 vs cuBLAS_ref: eq=%.4f%% max_err=%.5f" % (100 * float((v7_out == ref_v6).float().mean()), float((v7_out - ref_v6).abs().max())), flush=True)
    print("V7 vs V6        : eq=%.4f%% max_err=%.5f" % (100 * float((v7_out == v6_out).float().mean()), float((v7_out - v6_out).abs().max())), flush=True)
    t_v6 = bench_fn(lambda: (_C.moe_df11_mm(x, topk, sids, ex_ids, ntpp, num_valid, sm6, of6, bs6, v6_mid, 2 * I, H, 1, 4, e6p, e6k, e6v, e6c),
                             _eka_silu_mul_weight_kernel[grid](v6_mid, topk_w, v6_out, I, BLOCK=256)))
    t_v7 = bench_fn(lambda: _C.moe_df11_mm_act(x, topk, sids, ex_ids, ntpp, num_valid, sm7, of7, bs7, v7_out, 2 * I, H, topk_w, e7p, e7k, e7v, e7c))
    print("Layer1 w13 time: V6=%.2f us vs V7=%.2f us (diff=%.2f us -> x23=%.2f ms/step)" % (t_v6*1000, t_v7*1000, (t_v6-t_v7)*1000, (t_v6-t_v7)*23), flush=True)
    del w13, wg, wu, w13_inter, sm6, of6, bs6, sm7, of7, bs7

    # --- 2. embed_tokens DF11 gather ---
    print("\n=== 2. embed_tokens DF11 gather ===", flush=True)
    emb_k = [k for k in where if "embedding" in k and "weight" in k][0]
    print("embed key:", emb_k, flush=True)
    emb = load(emb_k).contiguous()
    Ne, Ke = emb.shape
    u = emb.view(torch.int16).to(torch.int32) & 0xFFFF
    ex = (u >> 7) & 0xFF
    eb = ex.view(Ne, Ke // 64, 64)
    base_e = (eb.amax(-1) - 15).clamp(min=0)
    d = eb - base_e[..., None]
    mask = (d < 0).view(Ne, Ke)
    cnt_e = mask.sum(-1).to(torch.int32)
    d = d.clamp(0, 15).view(Ne, Ke)
    SM_e = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8).contiguous()
    OFF_e = ((d[:, 0::2] & 0xF) | ((d[:, 1::2] & 0xF) << 4)).to(torch.uint8).contiguous()
    BASE_e = base_e.to(torch.uint8).contiguous()
    ep_e = torch.zeros(Ne + 1, dtype=torch.int32, device="cuda")
    ep_e[1:] = torch.cumsum(cnt_e, 0).to(torch.int32)
    n_esc = int(ep_e[-1])
    nn, kk = mask.nonzero(as_tuple=True)
    ek_e = kk.to(torch.int16).contiguous()
    ev_e = emb[nn, kk].contiguous()
    bf_bytes = emb.numel() * 2
    df_bytes = SM_e.numel() + OFF_e.numel() + BASE_e.numel() + ep_e.numel()*4 + ek_e.numel()*2 + ev_e.numel()*2
    print("embed [%d, %d]: BF16=%.2f MB -> DF11=%.2f MB (esc=%d, %.4f%%), saved=%.2f MB" % (
        Ne, Ke, bf_bytes/1e6, df_bytes/1e6, n_esc, 100*n_esc/emb.numel(), (bf_bytes-df_bytes)/1e6), flush=True)
    ids = torch.randint(0, Ne, (100,), device="cuda", dtype=torch.int64)
    ref_emb = F.embedding(ids, emb)
    out_emb = torch.empty(100, Ke, dtype=torch.bfloat16, device="cuda")
    ext.embed_df11_gather(ids, SM_e, OFF_e, BASE_e, ep_e, ek_e, ev_e, out_emb, Ke)
    torch.cuda.synchronize()
    print("embed DF11 bit-exact: %s" % torch.equal(out_emb, ref_emb), flush=True)
    t_emb_ref = bench_fn(lambda: F.embedding(ids, emb))
    t_emb_df  = bench_fn(lambda: ext.embed_df11_gather(ids, SM_e, OFF_e, BASE_e, ep_e, ek_e, ev_e, out_emb, Ke))
    print("embed time: torch=%.2f us vs DF11=%.2f us" % (t_emb_ref*1000, t_emb_df*1000), flush=True)
    del emb, SM_e, OFF_e, BASE_e

    # --- 3. causal_conv1d_update benchmark ---
    print("\n=== 3. causal_conv1d_update Triton vs CUDA ===", flush=True)
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    B, D, W = 100, 6144, 4
    S_slots = 128
    # vLLM allocates state as [S_slots, D, 3] with strides (3*D, 1, D) via .transpose(-1, -2)!
    st_backing = torch.randn(S_slots, W - 1, D, dtype=torch.bfloat16, device="cuda") * 0.5
    st_ref = st_backing.transpose(1, 2) # [S_slots, D, 3] stride (3*D, 1, D)
    st_cu  = st_ref.clone()
    xc = torch.randn(B, D, dtype=torch.bfloat16, device="cuda") * 0.5
    wt = torch.randn(D, W, dtype=torch.bfloat16, device="cuda") * 0.5
    wtT = wt.t().contiguous()
    bi = torch.randn(D, dtype=torch.bfloat16, device="cuda") * 0.1
    idx = torch.arange(B, dtype=torch.int32, device="cuda")
    qsl = torch.arange(B + 1, dtype=torch.int32, device="cuda")
    out_r = torch.empty(B, D, dtype=torch.bfloat16, device="cuda")
    out_c = torch.empty(B, D, dtype=torch.bfloat16, device="cuda")
    xt = xc.t().contiguous().transpose(0, 1).t() # wait: MambaMixer2 passes x_BC.transpose(0,1) shape (D, B) with stride (1, D)!
    xt = xc.t() # shape (D, B), stride (1, D)!
    ot = out_r.t()
    try:
        causal_conv1d_update(xt, st_ref, wt, bias=bi, activation="silu", conv_state_indices=idx,
                             query_start_loc=qsl, max_query_len=1, out=ot)
        ext.cuda_conv1d_update(xc, st_cu, idx, wt, wtT, bi, out_c, True)
        torch.cuda.synchronize()
        print("conv1d vec8 vs Triton: eq=%.4f%% max_err=%.6f state_eq=%.4f%%" % (
            100*float((out_c == out_r).float().mean()), float((out_c - out_r).abs().max()),
            100*float((st_cu[:B] == st_ref[:B]).float().mean())), flush=True)
        t_tr = bench_fn(lambda: causal_conv1d_update(xt, st_ref, wt, bias=bi, activation="silu", conv_state_indices=idx,
                                                     query_start_loc=qsl, max_query_len=1, out=ot))
    except Exception as e:
        print("Triton conv1d error:", repr(e), flush=True)
        t_tr = 0.0
    t_cu1 = bench_fn(lambda: ext.cuda_conv1d_update(xc, st_cu, idx, wt, wtT, bi, out_c, False))
    t_cu8 = bench_fn(lambda: ext.cuda_conv1d_update(xc, st_cu, idx, wt, wtT, bi, out_c, True))
    print("conv1d time: Triton=%.2f us (x23=%.3f ms) | CUDA=%.2f us (x23=%.3f ms) | CUDA-vec8=%.2f us (x23=%.3f ms)" % (
        t_tr*1000, t_tr*23, t_cu1*1000, t_cu1*23, t_cu8*1000, t_cu8*23), flush=True)

    # --- 4. Inspect vllm/v1/worker/mamba_utils.py and sample/gumbel.py ---
    print("\n=== 4. Source dump: mamba_utils.py & gumbel.py ===", flush=True)
    import vllm.v1.worker.mamba_utils as mu
    import vllm.v1.worker.gpu.sample.gumbel as gb
    print("--- mamba_utils.py ---", flush=True)
    print(open(inspect.getfile(mu)).read(), flush=True)
    print("--- gumbel.py ---", flush=True)
    print(open(inspect.getfile(gb)).read(), flush=True)

@app.local_entrypoint()
def main():
    run.remote()
