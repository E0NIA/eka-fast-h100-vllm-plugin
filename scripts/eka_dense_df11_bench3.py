"""eka_dense_df11_bench3.py -- Dense DF11 CUDA kernel v3:
  - Full W prefetch across the entire K-loop (zero exposed HBM latency on even OR odd tiles!)
  - XOR-swizzled SMEM (zero bank conflicts on cp.async and ldmatrix.x4)
  - Low-register af[2][4] pipelined ldsm -> mma
  - Benchmarks BOTH PACKED=true (DF11) and PACKED=false (BF16 in same fragment layout) vs cuBLAS
    across all EKA-1 dense shapes at M=100.

Run: modal run scripts/eka_dense_df11_bench3.py::main
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", "ninja",
                      extra_index_url="https://download.pytorch.org/whl/cu129")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-dense-df11-bench3")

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
__device__ __forceinline__ uint32_t ldg2(const void* p) {
  uint32_t r; asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ uint32_t ldg1(const uint8_t* p) {
  uint32_t r; asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(r) : "l"(p)); return r;
}
__device__ __forceinline__ void cp_async_16(void* smem, const void* gmem, int src_bytes) {
  uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(gmem), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;"); }

__device__ __forceinline__ uint32_t dec_pair_k4(uint32_t smw, int hi, uint32_t ob, uint32_t B2) {
  uint32_t P = prmt(smw, 0u, hi ? 0x4342u : 0x4140u);
  uint32_t M = (P & 0x007F007Fu) | ((P << 8) & 0x80008000u);
  uint32_t O = (ob & 0x0Fu) | ((ob & 0xF0u) << 12);
  return M | ((O + B2) << 7);
}
__device__ __forceinline__ uint32_t dec_pair_k5(uint32_t smw, int hi, uint32_t ob, uint32_t hi2, uint32_t B2) {
  uint32_t P = prmt(smw, 0u, hi ? 0x4342u : 0x4140u);
  uint32_t M = (P & 0x007F007Fu) | ((P << 8) & 0x80008000u);
  uint32_t O = (ob & 0x0Fu) | ((ob & 0xF0u) << 12) | ((hi2 & 1u) << 4) | ((hi2 & 2u) << 19);
  return M | ((O + B2) << 7);
}

struct Esc {
  const int* ptr;
  const int16_t* k;
  const __nv_bfloat16* val;
  const __nv_bfloat16* clamp;
};

template <bool PACKED>
struct WTile {
  uint4 s0, s1;
  uint2 o0, o1;
  uint32_t b0, b1;
  uint32_t h0, h1;
};

// Bank-conflict-free swizzle inside each 64-bf16 (128B) chunk:
// col in 0..63 (multiples of 8 bf16), row in 0..BM-1
__device__ __forceinline__ int swiz64(int row, int col) {
  return (row << 6) | (col ^ ((row & 7) << 3));
}

// BK = 128 per stage (two 64-wide K-tiles per stage, stored side-by-side as two swizzled 64-wide planes),
// 2 SMEM stages for A (cp.async), full W prefetch across every tile t -> t+1.
template <int MT, int WARPS, int GPW, bool PACKED, bool K5, bool SPLITK>
__global__ void __launch_bounds__(WARPS * 32)
dense_df11_k(const __nv_bfloat16* __restrict__ X,
             const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
             const uint8_t* __restrict__ BASE, const uint16_t* __restrict__ HI,
             const __nv_bfloat16* __restrict__ WB,
             void* __restrict__ C_out, int M, int N, int K, int split_k, Esc esc) {
  constexpr int BM = 16 * MT;
  constexpr int STAGE_ELEMS = BM * 128;          // 2 sub-tiles of BM * 64 bf16
  extern __shared__ __align__(16) __nv_bfloat16 smem[];
  __nv_bfloat16* As0 = smem;
  __nv_bfloat16* As1 = smem + STAGE_ELEMS;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int m0 = blockIdx.y * BM;
  const int sk = blockIdx.z;
  const int G = N / 8, T = K / 64;
  const int g0 = (blockIdx.x * WARPS + warp) * GPW;
  const int r = lane >> 2, q = lane & 3;

  const int t0 = (sk * T) / split_k;
  const int t1 = ((sk + 1) * T) / split_k;
  if (t0 >= t1) return;

  float acc[GPW][MT][4];
#pragma unroll
  for (int a = 0; a < GPW; ++a)
#pragma unroll
    for (int b = 0; b < MT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;

  auto copy_A2 = [&](__nv_bfloat16* dst, int t_start) {
    const int n_t = ((t_start + 1) < t1) ? 2 : 1;
    const int total_v = BM * 8 * n_t;
    const int k_base = t_start * 64;
    for (int i = threadIdx.x; i < total_v; i += WARPS * 32) {
      int sub = i / (BM * 8);
      int rem = i % (BM * 8);
      int row = rem >> 3;
      int col = (rem & 7) * 8;
      int gm = m0 + row;
      const void* gptr = (gm < M) ? (const void*)&X[(size_t)gm * K + k_base + sub * 64 + col] : (const void*)X;
      cp_async_16(&dst[sub * (BM * 64) + swiz64(row, col)], gptr, (gm < M) ? 16 : 0);
    }
    cp_async_commit();
  };

  auto load_W = [&](int t) {
    WTile<PACKED> x;
    if (g0 < G) {
      const size_t idx0 = (size_t)g0 * T + t;
      if constexpr (PACKED) {
        x.s0 = ldg16(SM + idx0 * 512 + lane * 16);
        x.o0 = ldg8(OFF + idx0 * 256 + lane * 8);
        x.b0 = ldg1(BASE + idx0 * 8 + r);
        if constexpr (K5) x.h0 = ldg2(HI + idx0 * 32 + lane);
        if constexpr (GPW == 2) {
          if (g0 + 1 < G) {
            const size_t idx1 = idx0 + T;
            x.s1 = ldg16(SM + idx1 * 512 + lane * 16);
            x.o1 = ldg8(OFF + idx1 * 256 + lane * 8);
            x.b1 = ldg1(BASE + idx1 * 8 + r);
            if constexpr (K5) x.h1 = ldg2(HI + idx1 * 32 + lane);
          }
        }
      } else {
        const __nv_bfloat16* p0 = WB + idx0 * 512 + lane * 16;
        x.s0 = ldg16(p0);
        x.s1 = ldg16(p0 + 8);
        if constexpr (GPW == 2) {
          if (g0 + 1 < G) {
            const __nv_bfloat16* p1 = WB + (idx0 + T) * 512 + lane * 16;
            uint4 w1a = ldg16(p1), w1b = ldg16(p1 + 8);
            x.o0 = make_uint2(w1a.x, w1a.y);
            x.o1 = make_uint2(w1a.z, w1a.w);
            x.b0 = w1b.x; x.b1 = w1b.y; x.h0 = w1b.z; x.h1 = w1b.w;
          }
        }
      }
    }
    return x;
  };

  int buf = 0;
  copy_A2(As0, t0);
  WTile<PACKED> cur = load_W(t0);
  cp_async_wait0();
  __syncthreads();

  for (int t = t0; t < t1; t += 2) {
    if (t + 2 < t1) copy_A2((buf ^ 1) ? As1 : As0, t + 2);
    __nv_bfloat16* As = buf ? As1 : As0;
    const int nt_here = ((t + 1) < t1) ? 2 : 1;

    for (int sub = 0; sub < nt_here; ++sub) {
      const int cur_t = t + sub;
      WTile<PACKED> nxt;
      if (cur_t + 1 < t1) nxt = load_W(cur_t + 1);
      if (g0 < G) {
        __nv_bfloat16* As_sub = As + sub * (BM * 64);
        if constexpr (PACKED) {
#pragma unroll
          for (int gi = 0; gi < GPW; ++gi) {
            if (gi == 1 && (g0 + 1) >= G) break;
            uint4 sv = gi ? cur.s1 : cur.s0;
            uint2 ov = gi ? cur.o1 : cur.o0;
            uint32_t bb = gi ? cur.b1 : cur.b0;
            uint32_t hh = gi ? cur.h1 : cur.h0;
            uint32_t B2 = bb | (bb << 16);
            uint32_t smw[4] = {sv.x, sv.y, sv.z, sv.w};
            uint32_t ofw[2] = {ov.x, ov.y};
            uint32_t b[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              uint32_t ob = (ofw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
              b[j] = K5 ? dec_pair_k5(smw[j >> 1], j & 1, ob, (hh >> (2 * j)) & 3u, B2)
                        : dec_pair_k4(smw[j >> 1], j & 1, ob, B2);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              const int col = s * 16 + (lane >> 4) * 8;
              const int row = lane & 15;
              const uint32_t b0 = b[2 * s], b1 = b[2 * s + 1];
#pragma unroll
              for (int m = 0; m < MT; ++m) {
                uint32_t af[4];
                ldsm_x4(af, &As_sub[swiz64(m * 16 + row, col)]);
                mma16816(acc[gi][m], af, b0, b1);
              }
            }
          }
        } else {
          // BF16 baseline (same layout)
#pragma unroll
          for (int gi = 0; gi < GPW; ++gi) {
            if (gi == 1 && (g0 + 1) >= G) break;
            uint32_t b[8];
            if (gi == 0) {
              b[0] = cur.s0.x; b[1] = cur.s0.y; b[2] = cur.s0.z; b[3] = cur.s0.w;
              b[4] = cur.s1.x; b[5] = cur.s1.y; b[6] = cur.s1.z; b[7] = cur.s1.w;
            } else {
              b[0] = cur.o0.x; b[1] = cur.o0.y; b[2] = cur.o1.x; b[3] = cur.o1.y;
              b[4] = cur.b0;   b[5] = cur.b1;   b[6] = cur.h0;   b[7] = cur.h1;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              const int col = s * 16 + (lane >> 4) * 8;
              const int row = lane & 15;
              const uint32_t b0 = b[2 * s], b1 = b[2 * s + 1];
#pragma unroll
              for (int m = 0; m < MT; ++m) {
                uint32_t af[4];
                ldsm_x4(af, &As_sub[swiz64(m * 16 + row, col)]);
                mma16816(acc[gi][m], af, b0, b1);
              }
            }
          }
        }
      }
      if (cur_t + 1 < t1) cur = nxt;
    }

    if (t + 2 < t1) {
      cp_async_wait0();
      __syncthreads();
      buf ^= 1;
    }
  }

  if (g0 >= G) return;
#pragma unroll
  for (int gi = 0; gi < GPW; ++gi) {
    if (gi == 1 && (g0 + 1) >= G) break;
    int n = (g0 + gi) * 8 + 2 * q;
    if constexpr (PACKED) {
      if (sk == 0 && esc.ptr != nullptr) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int i0 = __ldg(esc.ptr + n + c), i1 = __ldg(esc.ptr + n + c + 1);
          for (int i = i0; i < i1; ++i) {
            const int k = esc.k[i];
            const float tv = __bfloat162float(esc.val[i]), cv = __bfloat162float(esc.clamp[i]);
            const float dv = tv - cv;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
              int mr0 = m0 + m * 16 + r, mr1 = mr0 + 8;
              if (mr0 < M) acc[gi][m][c] = fmaf(__bfloat162float(__ldg(&X[(size_t)mr0 * K + k])), dv, acc[gi][m][c]);
              if (mr1 < M) acc[gi][m][2 + c] = fmaf(__bfloat162float(__ldg(&X[(size_t)mr1 * K + k])), dv, acc[gi][m][2 + c]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      int mr0 = m0 + m * 16 + r, mr1 = mr0 + 8;
      if constexpr (SPLITK) {
        float* C = (float*)C_out + ((size_t)sk * M) * N;
        if (mr0 < M) *(float2*)&C[(size_t)mr0 * N + n] = make_float2(acc[gi][m][0], acc[gi][m][1]);
        if (mr1 < M) *(float2*)&C[(size_t)mr1 * N + n] = make_float2(acc[gi][m][2], acc[gi][m][3]);
      } else {
        __nv_bfloat16* C = (__nv_bfloat16*)C_out;
        if (mr0 < M) *(__nv_bfloat162*)&C[(size_t)mr0 * N + n] = __floats2bfloat162_rn(acc[gi][m][0], acc[gi][m][1]);
        if (mr1 < M) *(__nv_bfloat162*)&C[(size_t)mr1 * N + n] = __floats2bfloat162_rn(acc[gi][m][2], acc[gi][m][3]);
      }
    }
  }
}

__global__ void splitk_reduce_k(const float* __restrict__ P, __nv_bfloat16* __restrict__ C,
                                int MN, int split_k) {
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 < MN) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int sk = 0; sk < split_k; ++sk) {
      float4 v = *(const float4*)&P[(size_t)sk * MN + idx];
      s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
    }
    *(__nv_bfloat162*)&C[idx] = __floats2bfloat162_rn(s0, s1);
    *(__nv_bfloat162*)&C[idx + 2] = __floats2bfloat162_rn(s2, s3);
  } else {
    for (int j = idx; j < min(idx + 4, MN); ++j) {
      float s = 0.f;
      for (int sk = 0; sk < split_k; ++sk) s += P[(size_t)sk * MN + j];
      C[j] = __float2bfloat16_rn(s);
    }
  }
}

static Esc make_esc(torch::Tensor ptr, torch::Tensor k, torch::Tensor val, torch::Tensor clamp) {
  Esc e{nullptr, nullptr, nullptr, nullptr};
  if (ptr.numel() > 0) {
    e.ptr = ptr.data_ptr<int>();
    e.k = (const int16_t*)k.data_ptr();
    e.val = (const __nv_bfloat16*)val.data_ptr();
    e.clamp = (const __nv_bfloat16*)clamp.data_ptr();
  }
  return e;
}

template <int MT, int WARPS, int GPW, bool PACKED, bool K5, bool SPLITK>
void launch_dense(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                  torch::Tensor WB, torch::Tensor C, torch::Tensor WS, int64_t M, int64_t N, int64_t K,
                  int64_t split_k, Esc es) {
  constexpr int BM = 16 * MT;
  int G = N / 8;
  int units = (G + GPW - 1) / GPW;
  dim3 grid((units + WARPS - 1) / WARPS, (M + BM - 1) / BM, (int)split_k);
  size_t smem = (size_t)2 * BM * 128 * 2;
  auto kern = dense_df11_k<MT, WARPS, GPW, PACKED, K5, SPLITK>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  const uint8_t* sm_p = PACKED ? SM.data_ptr<uint8_t>() : nullptr;
  const uint8_t* off_p = PACKED ? OFF.data_ptr<uint8_t>() : nullptr;
  const uint8_t* base_p = PACKED ? BASE.data_ptr<uint8_t>() : nullptr;
  const uint16_t* hi_p = (PACKED && K5) ? (const uint16_t*)HI.data_ptr() : nullptr;
  const __nv_bfloat16* wb_p = PACKED ? nullptr : (const __nv_bfloat16*)WB.data_ptr();
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WARPS * 32, smem, stream>>>(
      (const __nv_bfloat16*)X.data_ptr(), sm_p, off_p, base_p, hi_p, wb_p,
      out_ptr, (int)M, (int)N, (int)K, (int)split_k, es);
  if constexpr (SPLITK) {
    int MN = (int)(M * N);
    int n4 = (MN + 3) / 4;
    splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(
        WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

void dense_df11_mm(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                   torch::Tensor WB, torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K, int64_t packed,
                   int64_t k5, int64_t mt, int64_t warps, int64_t gpw, int64_t split_k,
                   torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp) {
  int64_t M = X.size(0);
  Esc es = make_esc(esc_ptr, esc_k, esc_val, esc_clamp);
  #define DISP_SK(MT_, W_, G_, P_, K5_) \
    if (split_k > 1) launch_dense<MT_, W_, G_, P_, K5_, true>(X, SM, OFF, BASE, HI, WB, C, WS, M, N, K, split_k, es); \
    else launch_dense<MT_, W_, G_, P_, K5_, false>(X, SM, OFF, BASE, HI, WB, C, WS, M, N, K, 1, es);
  #define DISP_PK(MT_, W_, G_) \
    if (packed) { if (k5) { DISP_SK(MT_, W_, G_, true, true) } else { DISP_SK(MT_, W_, G_, true, false) } } \
    else { DISP_SK(MT_, W_, G_, false, false) }
  #define DISP_W(MT_) \
    if (warps == 4 && gpw == 1) { DISP_PK(MT_, 4, 1) } \
    else if (warps == 4 && gpw == 2) { DISP_PK(MT_, 4, 2) } \
    else if (warps == 8 && gpw == 1) { DISP_PK(MT_, 8, 1) } \
    else if (warps == 8 && gpw == 2) { DISP_PK(MT_, 8, 2) } \
    else { DISP_PK(MT_, 16, 1) }
  if (mt == 4) { DISP_W(4) }
  else { DISP_W(7) }
  #undef DISP_W
  #undef DISP_PK
  #undef DISP_SK
}
'''

CPP_SRC = """
void dense_df11_mm(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                   torch::Tensor WB, torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K, int64_t packed,
                   int64_t k5, int64_t mt, int64_t warps, int64_t gpw, int64_t split_k,
                   torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);
"""

_PERM = None
def to_frag_2d(X):
    global _PERM
    import torch
    if _PERM is None or _PERM.device != X.device:
        _PERM = torch.tensor([16 * s + 2 * q + d for q in range(4) for s in range(4) for d in (0, 1, 8, 9)],
                             device=X.device)
    N, K = X.shape
    return X.view(N // 8, 8, K // 64, 64)[..., _PERM].permute(0, 2, 1, 3).contiguous()

def encode_dense(W, k_bits=4):
    import torch
    N, K = W.shape
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ex = (u >> 7) & 0xFF
    eb = ex.view(N, K // 64, 64)
    mx = eb.amax(-1)
    win = (1 << k_bits) - 1
    base = (mx - win).clamp(min=0)
    d = eb - base[..., None]
    mask = (d < 0).view(N, K)
    cnt = mask.sum(-1).to(torch.int32)
    d = d.clamp(0, win).view(N, K)
    sm = ((u >> 8) & 0x80) | (u & 0x7F)
    SM = to_frag_2d(sm).to(torch.uint8)
    df = to_frag_2d(d)
    OFF = ((df[..., 0::2] & 0xF) | ((df[..., 1::2] & 0xF) << 4)).to(torch.uint8)
    BASE = base.view(N // 8, 8, K // 64).permute(0, 2, 1).contiguous().to(torch.uint8)
    if k_bits == 5:
        bits4 = ((df.view(N // 8, K // 64, 32, 16) >> 4) & 1).to(torch.int32)
        shifts = torch.arange(16, device=W.device, dtype=torch.int32)
        HI = (bits4 << shifts).sum(-1).to(torch.int16).contiguous()
    else:
        HI = torch.empty(0, dtype=torch.int16, device=W.device)
    ptr = torch.zeros(N + 1, dtype=torch.int32, device=W.device)
    ptr[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    n_esc = int(ptr[-1])
    if n_esc == 0:
        z = torch.empty(0, dtype=torch.int32, device=W.device)
        esc = dict(ptr=z, k=z.to(torch.int16), val=z.to(torch.bfloat16), clamp=z.to(torch.bfloat16), n=0)
    else:
        nn, kk = mask.nonzero(as_tuple=True)
        clamped = (((u >> 8) & 0x80) << 8) | ((base.repeat_interleave(64, -1) + d) << 7) | (u & 0x7F)
        esc = dict(ptr=ptr, k=kk.to(torch.int16), val=W[nn, kk].contiguous(),
                   clamp=clamped[nn, kk].to(torch.int32).to(torch.int16).view(torch.bfloat16), n=n_esc)
    return SM, OFF, BASE, HI, esc, k_bits

@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1800, memory=131072)
def run():
    import glob
    import torch
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline

    VOL.reload()
    print(torch.cuda.get_device_name(), flush=True)
    ext = load_inline("eka_dense_df11_v3", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["dense_df11_mm"], extra_cuda_cflags=["-O3", "-Xptxas=-v"], verbose=False)

    where = {}
    for f in sorted(glob.glob("/vol/repo/*.safetensors")):
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                where[k] = f
    def load(k):
        with safe_open(where[k], framework="pt", device="cuda") as sf:
            return sf.get_tensor(k)

    def bench_fn(fn, it=80, warm=15):
        for _ in range(warm): fn()
        torch.cuda.synchronize()
        st = torch.cuda.Event(enable_timing=True); en = torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(it): fn()
        en.record(); torch.cuda.synchronize()
        return st.elapsed_time(en) / it

    w_in = torch.cat([
        load("model.decoder.layers.1.mlp.fc1_latent_proj.weight"),
        load("model.decoder.layers.1.mlp.shared_experts.linear_fc1.gate_proj.weight"),
        load("model.decoder.layers.1.mlp.shared_experts.linear_fc1.up_proj.weight"),
        load("model.decoder.layers.1.mlp.router.weight").to(torch.bfloat16),
    ], 0).contiguous()
    w_out = torch.cat([
        load("model.decoder.layers.1.mlp.fc2_latent_proj.weight"),
        load("model.decoder.layers.1.mlp.shared_experts.linear_fc2.weight"),
    ], 1).contiguous()
    mamba_in = torch.cat([
        load("model.decoder.layers.0.mixer.in_proj.weight.z"),
        load("model.decoder.layers.0.mixer.in_proj.weight.x"),
        load("model.decoder.layers.0.mixer.in_proj.weight.B"),
        load("model.decoder.layers.0.mixer.in_proj.weight.C"),
        load("model.decoder.layers.0.mixer.in_proj.weight.dt"),
    ], 0).contiguous()
    mamba_out = load("model.decoder.layers.0.mixer.out_proj.weight").contiguous()
    mla_qkv_a = torch.cat([
        load("model.decoder.layers.5.self_attention.linear_q_down_proj.weight"),
        load("model.decoder.layers.5.self_attention.linear_kv_down_proj.weight"),
    ], 0).contiguous()
    mla_qb = load("model.decoder.layers.5.self_attention.linear_q_up_proj.weight").contiguous()
    mla_o = load("model.decoder.layers.5.self_attention.linear_proj.weight").contiguous()
    lm_head = load("output_layer.weight").contiguous()

    shapes = [
        ("w_in", w_in, 23, 4),
        ("w_out", w_out, 23, 4),
        ("mamba_in", mamba_in, 23, 4),
        ("mamba_out", mamba_out, 23, 4),
        ("mla_qkv_a", mla_qkv_a, 6, 4),
        ("mla_qb", mla_qb, 6, 5),
        ("mla_o", mla_o, 6, 4),
        ("lm_head", lm_head, 1, 4),
    ]

    M = 100
    torch.manual_seed(0)
    ws = torch.empty(16 * 128 * 10304, dtype=torch.float32, device="cuda")
    z = torch.empty(0, dtype=torch.int32, device="cuda")

    tot_cublas_ms = 0.0
    tot_df11_ms = 0.0

    for name, W, mult, kb in shapes:
        N, K = W.shape
        SM, OFF, BASE, HI, esc, k_bits = encode_dense(W, k_bits=kb)
        k5 = int(k_bits == 5)
        WB = to_frag_2d(W).contiguous() if name in ("w_in", "w_out", "lm_head") else torch.empty(0, dtype=torch.bfloat16, device="cuda")
        pk_bytes = SM.numel() + OFF.numel() + BASE.numel() + HI.numel() * 2 + esc["n"] * 6
        bf_bytes = W.numel() * 2

        X = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
        ref_cb = torch.nn.functional.linear(X, W)
        t_cb = bench_fn(lambda: torch.nn.functional.linear(X, W))

        configs = []
        bf_configs = []
        for mt in (7, 4):
            for warps, gpw in ((4, 1), (4, 2), (8, 1), (8, 2), (16, 1)):
                for sk in (1, 2, 3, 4, 6, 8, 12):
                    if sk > K // 64 or (sk > 1 and sk * M * N > ws.numel()):
                        continue
                    C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
                    t_df = bench_fn(lambda: ext.dense_df11_mm(
                        X, SM, OFF, BASE, HI, WB, C, ws, N, K, 1, k5, mt, warps, gpw, sk,
                        esc["ptr"], esc["k"], esc["val"], esc["clamp"]))
                    configs.append((t_df, mt, warps, gpw, sk))
                    if WB.numel() > 0:
                        t_bf = bench_fn(lambda: ext.dense_df11_mm(
                            X, SM, OFF, BASE, HI, WB, C, ws, N, K, 0, 0, mt, warps, gpw, sk,
                            z, z.to(torch.int16), z.to(torch.bfloat16), z.to(torch.bfloat16)))
                        bf_configs.append((t_bf, mt, warps, gpw, sk))

        configs.sort()
        best_t, mt, warps, gpw, sk = configs[0]
        C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        ext.dense_df11_mm(X, SM, OFF, BASE, HI, WB, C, ws, N, K, 1, k5, mt, warps, gpw, sk,
                          esc["ptr"], esc["k"], esc["val"], esc["clamp"])
        torch.cuda.synchronize()
        same_cb = float((C == ref_cb).float().mean())

        bf_str = ""
        if bf_configs:
            bf_configs.sort()
            bt, bmt, bw, bg, bsk = bf_configs[0]
            bf_str = " | our_BF16 %6.2f us (%.2f TB/s, [mt=%d w=%d g=%d sk=%d])" % (
                bt * 1000, bf_bytes / (bt * 1e-3) / 1e12, bmt, bw, bg, bsk)

        tot_cublas_ms += mult * t_cb
        tot_df11_ms += mult * best_t
        print("%-10s [%6d,%5d] x%2d | cuBLAS %6.2f us (%.2f TB/s) | DF11 %6.2f us (%.2f eff, %.2f pk TB/s) "
              "[mt=%d w=%d g=%d sk=%d] | vs cuBLAS %.2fx | eq_cb %.4f%%%s" % (
                  name, N, K, mult, t_cb * 1000, bf_bytes / (t_cb * 1e-3) / 1e12,
                  best_t * 1000, bf_bytes / (best_t * 1e-3) / 1e12, pk_bytes / (best_t * 1e-3) / 1e12,
                  mt, warps, gpw, sk, t_cb / best_t, 100 * same_cb, bf_str), flush=True)
        for rank, (tt, mt_, w_, g_, sk_) in enumerate(configs[:3]):
            print("    #%d: %6.2f us (mt=%d w=%d g=%d sk=%d)" % (rank + 1, tt * 1000, mt_, w_, g_, sk_), flush=True)
        del WB, SM, OFF, BASE, HI

    print("\nTOTAL DENSE (M=%d): cuBLAS %.3f ms -> DF11 %.3f ms (saves %.3f ms)" % (
        M, tot_cublas_ms, tot_df11_ms, tot_cublas_ms - tot_df11_ms), flush=True)

@app.local_entrypoint()
def main():
    run.remote()
