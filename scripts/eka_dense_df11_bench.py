"""eka_dense_df11_bench.py -- standalone benchmark + exactness check for:
  1. Dense DF11 CUDA kernel v2 (BK=128 double-buffered cp.async, low-reg af[4], WARPS=4/8/16, Split-K)
     on ALL real EKA-1 dense linear shapes at M=100 vs cuBLAS and a like-for-like BF16 kernel.
  2. V7 epilogue (`moe_df11_mm_act`) exactness check vs `moe_df11_mm` + `_eka_silu_mul_weight_kernel`.

Run: modal run scripts/eka_dense_df11_bench.py::main
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", "ninja",
                      extra_index_url="https://download.pytorch.org/whl/cu129")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-dense-df11-bench")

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
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(gmem), "r"(src_bytes));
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

template <bool K5>
struct DTile {
  uint4 s0;
  uint2 o0;
  uint32_t b0;
  uint32_t h0;
};

// Dense DF11 matmul v2: BK=128 double-buffered in dynamic SMEM (2 K-tiles of 64 per stage).
// GPW=1 (1 group per warp) keeps accumulator registers small (28 floats at MT=7) for high occupancy.
template <int MT, int WARPS, bool K5, bool SPLITK>
__global__ void __launch_bounds__(WARPS * 32)
dense_df11_k(const __nv_bfloat16* __restrict__ X,
             const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
             const uint8_t* __restrict__ BASE, const uint16_t* __restrict__ HI,
             void* __restrict__ C_out, int M, int N, int K, int split_k, Esc esc) {
  constexpr int BM = 16 * MT;
  constexpr int BKS = 128 + 8;
  extern __shared__ __align__(16) __nv_bfloat16 smem[];
  __nv_bfloat16* As0 = smem;
  __nv_bfloat16* As1 = smem + BM * BKS;

  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int m0 = blockIdx.y * BM;
  const int sk = blockIdx.z;
  const int G = N / 8, T = K / 64;
  const int g = blockIdx.x * WARPS + warp;
  const int r = lane >> 2, q = lane & 3;

  const int t0 = (sk * T) / split_k;
  const int t1 = ((sk + 1) * T) / split_k;
  if (t0 >= t1) return;

  float acc[MT][4];
#pragma unroll
  for (int b = 0; b < MT; ++b)
#pragma unroll
    for (int c = 0; c < 4; ++c) acc[b][c] = 0.f;

  auto copy_A2 = [&](__nv_bfloat16* dst, int t_start) {
    // Copy BM x 128 (or 64 if t_start+1 == t1) bf16 = BM * 16 uint4s
    const int n_t = ((t_start + 1) < t1) ? 2 : 1;
    const int cols_v = n_t * 8;                    // 16 or 8 uint4s per row
    const int total_v = BM * cols_v;
    const int k_base = t_start * 64;
    for (int i = threadIdx.x; i < total_v; i += WARPS * 32) {
      int row = i / cols_v;
      int col = (i % cols_v) * 8;
      int gm = m0 + row;
      const void* gptr = (gm < M) ? (const void*)&X[(size_t)gm * K + k_base + col] : (const void*)X;
      cp_async_16(&dst[row * BKS + col], gptr, (gm < M) ? 16 : 0);
    }
    cp_async_commit();
  };

  auto load_W = [&](int t) {
    DTile<K5> x;
    if (g < G) {
      const size_t idx = (size_t)g * T + t;
      x.s0 = ldg16(SM + idx * 512 + lane * 16);
      x.o0 = ldg8(OFF + idx * 256 + lane * 8);
      x.b0 = ldg1(BASE + idx * 8 + r);
      if constexpr (K5) x.h0 = ldg2(HI + idx * 32 + lane);
      else x.h0 = 0;
    }
    return x;
  };

  int buf = 0;
  copy_A2(As0, t0);
  cp_async_wait0();
  __syncthreads();

  for (int t = t0; t < t1; t += 2) {
    if (t + 2 < t1) copy_A2((buf ^ 1) ? As1 : As0, t + 2);
    __nv_bfloat16* As = buf ? As1 : As0;
    const int nt_here = ((t + 1) < t1) ? 2 : 1;

    DTile<K5> cur = load_W(t);
    for (int sub = 0; sub < nt_here; ++sub) {
      DTile<K5> nxt;
      if (sub == 0 && nt_here == 2) nxt = load_W(t + 1);
      if (g < G) {
        uint32_t B2 = cur.b0 | (cur.b0 << 16);
        uint32_t smw[4] = {cur.s0.x, cur.s0.y, cur.s0.z, cur.s0.w};
        uint32_t ofw[2] = {cur.o0.x, cur.o0.y};
        uint32_t b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t ob = (ofw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
          b[j] = K5 ? dec_pair_k5(smw[j >> 1], j & 1, ob, (cur.h0 >> (2 * j)) & 3u, B2)
                    : dec_pair_k4(smw[j >> 1], j & 1, ob, B2);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int k_off = sub * 64 + s * 16 + (lane >> 4) * 8;
          const uint32_t b0 = b[2 * s], b1 = b[2 * s + 1];
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            uint32_t af[4];
            ldsm_x4(af, &As[(m * 16 + (lane & 15)) * BKS + k_off]);
            mma16816(acc[m], af, b0, b1);
          }
        }
      }
      cur = nxt;
    }

    if (t + 2 < t1) {
      cp_async_wait0();
      __syncthreads();
      buf ^= 1;
    }
  }

  if (g >= G) return;
  int n = g * 8 + 2 * q;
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
          if (mr0 < M) acc[m][c] = fmaf(__bfloat162float(__ldg(&X[(size_t)mr0 * K + k])), dv, acc[m][c]);
          if (mr1 < M) acc[m][2 + c] = fmaf(__bfloat162float(__ldg(&X[(size_t)mr1 * K + k])), dv, acc[m][2 + c]);
        }
      }
    }
  }
#pragma unroll
  for (int m = 0; m < MT; ++m) {
    int mr0 = m0 + m * 16 + r, mr1 = mr0 + 8;
    if constexpr (SPLITK) {
      float* C = (float*)C_out + ((size_t)sk * M) * N;
      if (mr0 < M) *(float2*)&C[(size_t)mr0 * N + n] = make_float2(acc[m][0], acc[m][1]);
      if (mr1 < M) *(float2*)&C[(size_t)mr1 * N + n] = make_float2(acc[m][2], acc[m][3]);
    } else {
      __nv_bfloat16* C = (__nv_bfloat16*)C_out;
      if (mr0 < M) *(__nv_bfloat162*)&C[(size_t)mr0 * N + n] = __floats2bfloat162_rn(acc[m][0], acc[m][1]);
      if (mr1 < M) *(__nv_bfloat162*)&C[(size_t)mr1 * N + n] = __floats2bfloat162_rn(acc[m][2], acc[m][3]);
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

__global__ void dense_df11_unpack_k(const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
                                    const uint8_t* __restrict__ BASE, const uint16_t* __restrict__ HI,
                                    __nv_bfloat16* __restrict__ W, int N, int K, int k5) {
  const int G = N / 8, T = K / 64;
  const size_t total = (size_t)G * T * 32;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= total) return;
  const int lane = (int)(tid & 31);
  const size_t idx = tid >> 5;
  const int t = (int)(idx % T);
  const int g = (int)(idx / T);
  const int r = lane >> 2, q = lane & 3;
  uint4 sv = ldg16(SM + idx * 512 + lane * 16);
  uint2 ov = ldg8(OFF + idx * 256 + lane * 8);
  uint32_t bb = ldg1(BASE + idx * 8 + r);
  uint32_t hh = k5 ? ldg2(HI + idx * 32 + lane) : 0u;
  uint32_t B2 = bb | (bb << 16);
  uint32_t smw[4] = {sv.x, sv.y, sv.z, sv.w};
  uint32_t ofw[2] = {ov.x, ov.y};
  int nr = g * 8 + r;
  __nv_bfloat16* row = W + (size_t)nr * K + t * 64;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t ob = (ofw[j >> 2] >> (8 * (j & 3))) & 0xFFu;
    uint32_t v = k5 ? dec_pair_k5(smw[j >> 1], j & 1, ob, (hh >> (2 * j)) & 3u, B2)
                    : dec_pair_k4(smw[j >> 1], j & 1, ob, B2);
    int k0 = 16 * (j >> 1) + 2 * q + ((j & 1) ? 8 : 0);
    *(uint32_t*)(row + k0) = v;
  }
}

__global__ void dense_df11_fix_k(__nv_bfloat16* __restrict__ W, const int* __restrict__ ptr,
                                 const int16_t* __restrict__ ek, const __nv_bfloat16* __restrict__ ev,
                                 int N, int K) {
  const size_t n = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= (size_t)N) return;
  for (int i = ptr[n]; i < ptr[n + 1]; ++i) W[n * K + ek[i]] = ev[i];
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

void dense_df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                       torch::Tensor W, int64_t N, int64_t K, int64_t k5,
                       torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val) {
  size_t total = (size_t)(N / 8) * (K / 64) * 32;
  unsigned blocks = (unsigned)((total + 255) / 256);
  auto stream = at::cuda::getCurrentCUDAStream();
  const uint16_t* hi_ptr = k5 ? (const uint16_t*)HI.data_ptr() : nullptr;
  dense_df11_unpack_k<<<blocks, 256, 0, stream>>>(
      SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(), BASE.data_ptr<uint8_t>(), hi_ptr,
      (__nv_bfloat16*)W.data_ptr(), (int)N, (int)K, (int)k5);
  if (esc_ptr.numel() > 0) {
    dense_df11_fix_k<<<(unsigned)((N + 255) / 256), 256, 0, stream>>>(
        (__nv_bfloat16*)W.data_ptr(), esc_ptr.data_ptr<int>(), (const int16_t*)esc_k.data_ptr(),
        (const __nv_bfloat16*)esc_val.data_ptr(), (int)N, (int)K);
  }
}

template <int MT, int WARPS, bool K5, bool SPLITK>
void launch_dense(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                  torch::Tensor C, torch::Tensor WS, int64_t M, int64_t N, int64_t K, int64_t split_k, Esc es) {
  constexpr int BM = 16 * MT;
  int G = N / 8;
  dim3 grid((G + WARPS - 1) / WARPS, (M + BM - 1) / BM, (int)split_k);
  size_t smem = (size_t)2 * BM * (128 + 8) * 2;
  auto kern = dense_df11_k<MT, WARPS, K5, SPLITK>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  const uint16_t* hi_ptr = K5 ? (const uint16_t*)HI.data_ptr() : nullptr;
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WARPS * 32, smem, stream>>>(
      (const __nv_bfloat16*)X.data_ptr(), SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(),
      BASE.data_ptr<uint8_t>(), hi_ptr, out_ptr, (int)M, (int)N, (int)K, (int)split_k, es);
  if constexpr (SPLITK) {
    int MN = (int)(M * N);
    int n4 = (MN + 3) / 4;
    splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(
        WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

void dense_df11_mm(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                   torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K, int64_t k5,
                   int64_t mt, int64_t warps, int64_t split_k,
                   torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp) {
  int64_t M = X.size(0);
  Esc es = make_esc(esc_ptr, esc_k, esc_val, esc_clamp);
  #define DISP_SK(MT_, W_, K5_) \
    if (split_k > 1) launch_dense<MT_, W_, K5_, true>(X, SM, OFF, BASE, HI, C, WS, M, N, K, split_k, es); \
    else launch_dense<MT_, W_, K5_, false>(X, SM, OFF, BASE, HI, C, WS, M, N, K, 1, es);
  #define DISP_K5(MT_, W_) \
    if (k5) { DISP_SK(MT_, W_, true) } else { DISP_SK(MT_, W_, false) }
  #define DISP_W(MT_) \
    if (warps == 4) { DISP_K5(MT_, 4) } \
    else if (warps == 8) { DISP_K5(MT_, 8) } \
    else { DISP_K5(MT_, 16) }
  if (mt == 1) { DISP_W(1) }
  else if (mt == 2) { DISP_W(2) }
  else if (mt == 4) { DISP_W(4) }
  else if (mt == 7) { DISP_W(7) }
  else { DISP_W(8) }
  #undef DISP_W
  #undef DISP_K5
  #undef DISP_SK
}
'''

CPP_SRC = """
void dense_df11_mm(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                   torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K, int64_t k5,
                   int64_t mt, int64_t warps, int64_t split_k,
                   torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);
void dense_df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor HI,
                       torch::Tensor W, int64_t N, int64_t K, int64_t k5,
                       torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val);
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
    assert N % 8 == 0 and K % 64 == 0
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
    ext = load_inline("eka_dense_df11_v2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["dense_df11_mm", "dense_df11_unpack"],
                      extra_cuda_cflags=["-O3", "-Xptxas=-v"], verbose=True)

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

    tot_cublas_ms = 0.0
    tot_df11_ms = 0.0
    tot_bf16_gb = 0.0
    tot_df11_gb = 0.0

    for name, W, mult, kb in shapes:
        N, K = W.shape
        SM, OFF, BASE, HI, esc, k_bits = encode_dense(W, k_bits=kb)
        k5 = int(k_bits == 5)
        U = torch.empty_like(W)
        ext.dense_df11_unpack(SM, OFF, BASE, HI, U, N, K, k5, esc["ptr"], esc["k"], esc["val"])
        torch.cuda.synchronize()
        exact_unpack = torch.equal(U.view(torch.int16), W.view(torch.int16))
        del U

        pk_bytes = SM.numel() + OFF.numel() + BASE.numel() + HI.numel() * 2 + esc["n"] * 6
        bf_bytes = W.numel() * 2
        tot_bf16_gb += mult * bf_bytes / 1e9
        tot_df11_gb += mult * pk_bytes / 1e9

        X = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
        ref_cb = torch.nn.functional.linear(X, W)
        ref_32 = torch.matmul(X.float(), W.float().T)
        t_cb = bench_fn(lambda: torch.nn.functional.linear(X, W))

        configs = []
        for mt in (7, 4):
            for warps in (4, 8, 16):
                for sk in (1, 2, 3, 4, 6, 8, 12):
                    if sk > K // 64 or (sk > 1 and sk * M * N > ws.numel()):
                        continue
                    C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
                    t_df = bench_fn(lambda: ext.dense_df11_mm(
                        X, SM, OFF, BASE, HI, C, ws, N, K, k5, mt, warps, sk,
                        esc["ptr"], esc["k"], esc["val"], esc["clamp"]))
                    configs.append((t_df, mt, warps, sk))

        configs.sort()
        best_t, mt, warps, sk = configs[0]
        C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        ext.dense_df11_mm(X, SM, OFF, BASE, HI, C, ws, N, K, k5, mt, warps, sk,
                          esc["ptr"], esc["k"], esc["val"], esc["clamp"])
        torch.cuda.synchronize()
        same_cb = float((C == ref_cb).float().mean())
        d_df = float((C.float() - ref_32).abs().max())
        d_cb = float((ref_cb.float() - ref_32).abs().max())

        tot_cublas_ms += mult * t_cb
        tot_df11_ms += mult * best_t
        print("%-10s [%6d,%5d] x%2d k%d esc=%7d (%.4f%%) unpack=%s | "
              "cuBLAS %6.2f us (%.2f TB/s) | DF11 %6.2f us (%.2f eff, %.2f pk TB/s) [mt=%d w=%d sk=%d] | "
              "speedup %.2fx | eq_cb %.4f%% max_err %.2e/%.2e" % (
                  name, N, K, mult, k_bits, esc["n"], 100 * esc["n"] / W.numel(), exact_unpack,
                  t_cb * 1000, bf_bytes / (t_cb * 1e-3) / 1e12,
                  best_t * 1000, bf_bytes / (best_t * 1e-3) / 1e12, pk_bytes / (best_t * 1e-3) / 1e12,
                  mt, warps, sk, t_cb / best_t, 100 * same_cb, d_df, d_cb), flush=True)
        for rank, (tt, mt_, w_, sk_) in enumerate(configs[:3]):
            print("    #%d: %6.2f us (mt=%d w=%d sk=%d)" % (rank + 1, tt * 1000, mt_, w_, sk_), flush=True)

    print("\nTOTAL DENSE (M=%d): BF16 %.3f GB -> DF11 %.3f GB (%.1f%%) | cuBLAS %.3f ms -> DF11 %.3f ms (saves %.3f ms)" % (
        M, tot_bf16_gb, tot_df11_gb, 100 * tot_df11_gb / tot_bf16_gb,
        tot_cublas_ms, tot_df11_ms, tot_cublas_ms - tot_df11_ms), flush=True)

@app.local_entrypoint()
def main():
    run.remote()
