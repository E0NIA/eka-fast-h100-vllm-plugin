"""DF11-style 12.1-bit expert weights for EKA-1's routed MoE (vLLM integration).

Format per expert matrix W [N, K] (bf16), 64-wide K tiles, groups of 8 output rows, pre-permuted into the mma.sync
m16n8k16 B-fragment order (lane 4r+q owns row r and k = 16s + 2q + {0,1,8,9}, s = 0..3):
  SM   uint8 [E, N/8, K/64, 8, 64]   sign | 7-bit mantissa
  OFF  uint8 [E, N/8, K/64, 8, 32]   two 4-bit exponent offsets per byte (fragment pairs)
  BASE uint8 [E, N/8, K/64, 8]       base exponent of the (row, tile)
exponent = base + offset, base = max exponent in the 64-weight run - 15. Weights below the window ("escapes",
~0.004%, all < 2^-15 x the run's largest weight) are clamped to the window bottom in this version (see report).
The routed kernel: one block = one expert's BM (16 or 32) sorted (token, k) rows from moe_align_block_size; rows are
gathered into shared memory, multiplied against the expert's packed weights decoded in registers, and scattered to
C[sorted_id]. Launches on the current stream (CUDA-graph safe).
"""
import os

import torch

CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint4 ldg16(const void* p) {
  uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r;
}
__device__ __forceinline__ uint2 ldg8(const void* p) {
  uint2 r; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg1(const uint8_t* p) {
  uint32_t r; asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint32_t dec_pair(uint32_t smw, int hi, uint32_t ob, uint32_t B2) {
  uint32_t P = prmt(smw, 0u, hi ? 0x4342u : 0x4140u);
  uint32_t M = (P & 0x007F007Fu) | ((P << 8) & 0x80008000u);
  uint32_t O = (ob & 0x0Fu) | ((ob & 0xF0u) << 12);
  return M | ((O + B2) << 7);
}

struct Tile { uint4 s0, s1; uint2 o0, o1; uint32_t b0, b1; };

// X rows: X[(sorted_id / xdiv) * K]; C rows: C[sorted_id * N]
// ACT: W rows are interleaved [gate_0, up_0, gate_1, up_1, ...]; each lane's column pair (2q, 2q+1) is one
// (gate, up) pair, so the epilogue writes act[id, j] = bf16(bf16(bf16(silu(bf16 g)) * bf16 u) * topk_w[id]) --
// the same roundings as silu_and_mul followed by the router-weight multiply -- and C has N/2 columns.
template <int MT, int WARPS, bool ACT>
__global__ void __launch_bounds__(WARPS * 32)
moe_df11(const __nv_bfloat16* __restrict__ X, int xdiv, const int* __restrict__ sorted_ids,
         const int* __restrict__ expert_ids, const int* __restrict__ ntpp, int num_valid,
         const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE,
         __nv_bfloat16* __restrict__ C, int N, int K, const float* __restrict__ topk_w) {
  constexpr int BM = 16 * MT;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int* ids = (int*)smem_raw;
  __nv_bfloat16* As = (__nv_bfloat16*)(smem_raw + 128);
  const int KS = K + 8;
  const int blk = blockIdx.y;
  if (blk * BM >= __ldg(ntpp)) return;
  const int e = __ldg(expert_ids + blk);
  if (e < 0) return;
  if (threadIdx.x < BM) ids[threadIdx.x] = __ldg(sorted_ids + blk * BM + threadIdx.x);
  __syncthreads();
  const int kv = K / 8;
  for (int i = threadIdx.x; i < BM * kv; i += blockDim.x) {
    int r = i / kv, c = (i % kv) * 8;
    int id = ids[r];
    uint4 v = make_uint4(0, 0, 0, 0);
    if (id < num_valid) v = *(const uint4*)&X[(size_t)(id / xdiv) * K + c];
    *(uint4*)&As[r * KS + c] = v;
  }
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int G = N / 8, T = K / 64;
  const int g0 = (blockIdx.x * WARPS + warp) * 2;
  if (g0 >= G) return;
  const bool two = (g0 + 1) < G;
  const int r = lane >> 2, q = lane & 3;
  float acc[2][MT][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < MT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  const size_t idx0 = ((size_t)e * G + g0) * T, idx1 = idx0 + T;
  auto load = [&](int t) {
    Tile x;
    x.s0 = ldg16(SM + (idx0 + t) * 512 + lane * 16);
    x.o0 = ldg8(OFF + (idx0 + t) * 256 + lane * 8);
    x.b0 = ldg1(BASE + (idx0 + t) * 8 + r);
    if (two) {
      x.s1 = ldg16(SM + (idx1 + t) * 512 + lane * 16);
      x.o1 = ldg8(OFF + (idx1 + t) * 256 + lane * 8);
      x.b1 = ldg1(BASE + (idx1 + t) * 8 + r);
    } else { x.s1 = make_uint4(0, 0, 0, 0); x.o1 = make_uint2(0, 0); x.b1 = 0; }
    return x;
  };
  Tile cur = load(0);
  for (int t = 0; t < T; ++t) {
    Tile nxt = cur;
    if (t + 1 < T) nxt = load(t + 1);
    uint32_t af[MT][4][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
      for (int s = 0; s < 4; ++s)
        ldsm_x4(af[m][s], &As[(m * 16 + (lane & 15)) * KS + t * 64 + s * 16 + (lane >> 4) * 8]);
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      if (gi == 1 && !two) break;
      uint4 sv = gi ? cur.s1 : cur.s0;
      uint2 ov = gi ? cur.o1 : cur.o0;
      uint32_t bb = gi ? cur.b1 : cur.b0;
      uint32_t B2 = bb | (bb << 16);
      uint32_t smw[4] = {sv.x, sv.y, sv.z, sv.w};
      uint32_t ofw[2] = {ov.x, ov.y};
      uint32_t b[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) b[j] = dec_pair(smw[j >> 1], j & 1, (ofw[j >> 2] >> (8 * (j & 3))) & 0xFFu, B2);
#pragma unroll
      for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int s = 0; s < 4; ++s) mma16816(acc[gi][m], af[m][s], b[2 * s], b[2 * s + 1]);
    }
    cur = nxt;
  }
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    if (gi == 1 && !two) break;
    int n = (g0 + gi) * 8 + 2 * q;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      int id0 = ids[m * 16 + r], id1 = ids[m * 16 + r + 8];
      if (ACT) {
        const int Nh = N / 2, j = n / 2;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int id = h ? id1 : id0;
          if (id >= num_valid) continue;
          float g = __bfloat162float(__float2bfloat16_rn(acc[gi][m][2 * h]));
          float u = __bfloat162float(__float2bfloat16_rn(acc[gi][m][2 * h + 1]));
          float sl = __bfloat162float(__float2bfloat16_rn(g / (1.0f + expf(-g))));
          float a = __bfloat162float(__float2bfloat16_rn(sl * u));
          C[(size_t)id * Nh + j] = __float2bfloat16_rn(a * __ldg(topk_w + id));
        }
      } else {
        if (id0 < num_valid)
          *(__nv_bfloat162*)&C[(size_t)id0 * N + n] = __floats2bfloat162_rn(acc[gi][m][0], acc[gi][m][1]);
        if (id1 < num_valid)
          *(__nv_bfloat162*)&C[(size_t)id1 * N + n] = __floats2bfloat162_rn(acc[gi][m][2], acc[gi][m][3]);
      }
    }
  }
}

// prefill path: unpack all experts to natural [E, N, K] bf16 (one thread = one lane fragment of one tile)
__global__ void df11_unpack_k(const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
                              const uint8_t* __restrict__ BASE, __nv_bfloat16* __restrict__ W, int E, int N, int K,
                              int interleaved) {
  const int G = N / 8, T = K / 64;
  const size_t total = (size_t)E * G * T * 32;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int lane = (int)(tid & 31);
  const size_t idx = tid >> 5;
  const int t = (int)(idx % T);
  const size_t eg = idx / T;
  const int g = (int)(eg % G), e = (int)(eg / G);
  const int r = lane >> 2, q = lane & 3;
  uint4 sv = ldg16(SM + idx * 512 + lane * 16);
  uint2 ov = ldg8(OFF + idx * 256 + lane * 8);
  uint32_t bb = ldg1(BASE + idx * 8 + r);
  uint32_t B2 = bb | (bb << 16);
  uint32_t smw[4] = {sv.x, sv.y, sv.z, sv.w};
  uint32_t ofw[2] = {ov.x, ov.y};
  int nr = g * 8 + r;
  if (interleaved) nr = (nr & 1) * (N / 2) + (nr >> 1);          // back to [gate; up] for the Triton path
  __nv_bfloat16* row = W + ((size_t)e * N + nr) * K + t * 64;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t v = dec_pair(smw[j >> 1], j & 1, (ofw[j >> 2] >> (8 * (j & 3))) & 0xFFu, B2);
    int k0 = 16 * (j >> 1) + 2 * q + ((j & 1) ? 8 : 0);
    *(uint32_t*)(row + k0) = v;
  }
}

void df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W, int64_t E, int64_t N,
                 int64_t K, int64_t interleaved) {
  size_t total = (size_t)E * (N / 8) * (K / 64) * 32;
  int threads = 256;
  unsigned blocks = (unsigned)((total + threads - 1) / threads);
  auto stream = at::cuda::getCurrentCUDAStream();
  df11_unpack_k<<<blocks, threads, 0, stream>>>(SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(),
                                               BASE.data_ptr<uint8_t>(), (__nv_bfloat16*)W.data_ptr(), (int)E,
                                               (int)N, (int)K, (int)interleaved);
}

template <int MT, int WARPS, bool ACT = false>
void launch(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp,
            int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor C,
            int64_t N, int64_t K, const float* topk_w = nullptr) {
  constexpr int BM = 16 * MT;
  int G = N / 8;
  int units = (G + 1) / 2;
  int nblk = sorted_ids.numel() / BM;
  dim3 grid((units + WARPS - 1) / WARPS, nblk);
  size_t smem = 128 + (size_t)BM * (K + 8) * 2;
  auto kern = moe_df11<MT, WARPS, ACT>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  kern<<<grid, WARPS * 32, smem, stream>>>(
      (const __nv_bfloat16*)X.data_ptr(), (int)xdiv, sorted_ids.data_ptr<int>(), expert_ids.data_ptr<int>(),
      ntpp.data_ptr<int>(), (int)num_valid, SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(),
      BASE.data_ptr<uint8_t>(), (__nv_bfloat16*)C.data_ptr(), (int)N, (int)K, topk_w);
}

void moe_df11_mm_act(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                     torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                     torch::Tensor C, int64_t N, int64_t K, torch::Tensor topk_w) {
  launch<1, 8, true>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K,
                     topk_w.data_ptr<float>());
}

void moe_df11_mm(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                 torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                 torch::Tensor C, int64_t N, int64_t K, int64_t mt, int64_t warps) {
  if (mt == 1) { if (warps == 8) launch<1, 8>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K);
                 else launch<1, 4>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K); }
  else { if (warps == 8) launch<2, 8>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K);
         else launch<2, 4>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K); }
}
'''
CPP_SRC = ("void moe_df11_mm(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids, "
           "torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, "
           "torch::Tensor C, int64_t N, int64_t K, int64_t mt, int64_t warps);\n"
           "void df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W, int64_t E, "
           "int64_t N, int64_t K, int64_t interleaved);\n"
           "void moe_df11_mm_act(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids, "
           "torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, "
           "torch::Tensor C, int64_t N, int64_t K, torch::Tensor topk_w);")

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline("eka_df11", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["moe_df11_mm", "df11_unpack", "moe_df11_mm_act"],
                           extra_cuda_cflags=["-O3"], verbose=False)
    return _EXT


_PERM = None


def _to_frag(X: torch.Tensor) -> torch.Tensor:
    global _PERM
    if _PERM is None or _PERM.device != X.device:
        _PERM = torch.tensor([16 * s + 2 * q + d for q in range(4) for s in range(4) for d in (0, 1, 8, 9)],
                             device=X.device)
    E, N, K = X.shape
    X = X.view(E, N // 8, 8, K // 64, 64)[..., _PERM]
    return X.permute(0, 1, 3, 2, 4).contiguous()


@torch.no_grad()
def encode(W: torch.Tensor, chunk: int = 16):
    """W [E, N, K] bf16 -> (SM, OFF, BASE, n_escapes). Processed `chunk` experts at a time to bound memory."""
    E, N, K = W.shape
    assert N % 8 == 0 and K % 64 == 0
    SM = torch.empty(E, N // 8, K // 64, 8, 64, dtype=torch.uint8, device=W.device)
    OFF = torch.empty(E, N // 8, K // 64, 8, 32, dtype=torch.uint8, device=W.device)
    BASE = torch.empty(E, N // 8, K // 64, 8, dtype=torch.uint8, device=W.device)
    esc = 0
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        u = W[e0:e1].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(e1 - e0, N, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = eb - base[..., None]
        esc += int((d < 0).sum())
        d = d.clamp(0, 15).view(e1 - e0, N, K)
        sm = ((u >> 8) & 0x80) | (u & 0x7F)
        SM[e0:e1] = _to_frag(sm).to(torch.uint8)
        df = _to_frag(d)
        OFF[e0:e1] = (df[..., 0::2] | (df[..., 1::2] << 4)).to(torch.uint8)
        BASE[e0:e1] = base.view(e1 - e0, N // 8, 8, K // 64).permute(0, 1, 3, 2).to(torch.uint8)
        del u, ex, eb, base, d, sm, df
    return SM, OFF, BASE, esc
