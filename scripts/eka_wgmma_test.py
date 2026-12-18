"""eka_wgmma_test.py -- Test Hopper WGMMA (sm_90a) DF11 (2-ahead W prefetch + overlapped decode)
and WGMMA BF16 (2-stage cp.async) vs cuBLAS at M=100.
Run: modal run scripts/eka_wgmma_test.py::main
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", "ninja",
                      extra_index_url="https://download.pytorch.org/whl/cu129")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0a"}))
app = modal.App("eka1-wgmma-test")

CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r;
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

__device__ __forceinline__ uint64_t make_desc_sw128(const void* smem_ptr, int k16_off) {
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(smem_ptr) + (uint32_t)k16_off * 32u;
  uint64_t d = 0;
  d |= (uint64_t)((addr >> 4) & 0x3FFF);
  d |= (uint64_t)(8ull) << 16;
  d |= (uint64_t)(64ull) << 32;
  d |= (uint64_t)(1ull) << 62;
  return d;
}

__device__ __forceinline__ void warpgroup_arrive() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void warpgroup_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void warpgroup_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ void wgmma_m64n64k16(float* d, uint64_t desc_a, uint64_t desc_b) {
  asm volatile(
    "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
    " %32, %33, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "l"(desc_a), "l"(desc_b));
}

__device__ __forceinline__ int swiz64(int row, int col) {
  return (row << 6) | (col ^ ((row & 7) << 3));
}

struct Esc {
  const int* ptr;
  const int16_t* k;
  const __nv_bfloat16* val;
  const __nv_bfloat16* clamp;
};

template <int GPW>
struct WRaw {
  uint4 sv[GPW];
  uint2 ov[GPW];
  uint32_t bb[GPW];
};

// 2-stage A + 2-stage Bs + 2-tile-ahead W prefetch (w1 for t+1, w2 for t+2)
template <int WG, int N_TILES, bool SPLITK>
__global__ void __launch_bounds__(WG * 128)
wgmma_df11_k(const __nv_bfloat16* __restrict__ X,
             const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
             const uint8_t* __restrict__ BASE,
             void* __restrict__ C_out, int M, int N, int K, int split_k, Esc esc) {
  constexpr int BM = WG * 64, BN = N_TILES * 64;
  constexpr int A_ELEMS = BM * 64, B_ELEMS = BN * 64;
  extern __shared__ __align__(1024) __nv_bfloat16 smem[];
  __nv_bfloat16* As0 = smem;
  __nv_bfloat16* Bs0 = smem + A_ELEMS;
  __nv_bfloat16* As1 = smem + A_ELEMS + B_ELEMS;
  __nv_bfloat16* Bs1 = smem + 2 * A_ELEMS + B_ELEMS;

  const int tid = threadIdx.x;
  const int wg = tid >> 7, wg_tid = tid & 127;
  const int warp = wg_tid >> 5, lane = wg_tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, sk = blockIdx.z;
  const int G = N / 8, T = K / 64;
  const int t0 = (sk * T) / split_k, t1 = ((sk + 1) * T) / split_k;
  if (t0 >= t1) return;

  float acc[N_TILES][32];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[nt][i] = 0.f;

  constexpr int TOTAL_W = WG * 4;
  constexpr int G_PER_W = (BN / 8) / TOTAL_W;
  const int my_warp = tid >> 5;
  const int g_base = (n0 / 8) + my_warp * G_PER_W;

  auto copy_A = [&](__nv_bfloat16* dst, int t) {
    constexpr int total_v = BM * 8;
    const int k_base = t * 64;
#pragma unroll
    for (int i = tid; i < total_v; i += WG * 128) {
      int row = i >> 3, col = (i & 7) * 8;
      int gm = m0 + row;
      const void* gptr = (gm < M) ? (const void*)&X[(size_t)gm * K + k_base + col] : (const void*)X;
      cp_async_16(&dst[swiz64(row, col)], gptr, (gm < M) ? 16 : 0);
    }
    cp_async_commit();
  };

  auto load_W = [&](int t) {
    WRaw<G_PER_W> w;
#pragma unroll
    for (int gi = 0; gi < G_PER_W; ++gi) {
      int g = g_base + gi;
      if (g < G) {
        const size_t idx = (size_t)g * T + t;
        w.sv[gi] = ldg16(SM + idx * 512 + lane * 16);
        w.ov[gi] = ldg8(OFF + idx * 256 + lane * 8);
        w.bb[gi] = ldg1(BASE + idx * 8 + r);
      }
    }
    return w;
  };

  auto decode_B = [&](__nv_bfloat16* dst, const WRaw<G_PER_W>& w) {
#pragma unroll
    for (int gi = 0; gi < G_PER_W; ++gi) {
      if (g_base + gi < G) {
        uint32_t B2 = w.bb[gi] | (w.bb[gi] << 16);
        uint32_t smw[4] = {w.sv[gi].x, w.sv[gi].y, w.sv[gi].z, w.sv[gi].w};
        uint32_t ofw[2] = {w.ov[gi].x, w.ov[gi].y};
        int row = my_warp * G_PER_W * 8 + gi * 8 + r;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          uint32_t b0 = dec_pair_k4(smw[s], 0, (ofw[s >> 1] >> (8 * (s & 1) * 2)) & 0xFFu, B2);
          uint32_t b1 = dec_pair_k4(smw[s], 1, (ofw[s >> 1] >> (8 * ((s & 1) * 2 + 1))) & 0xFFu, B2);
          int k0 = 16 * s + 2 * q;
          *(uint32_t*)&dst[swiz64(row, k0)] = b0;
          *(uint32_t*)&dst[swiz64(row, k0 + 8)] = b1;
        }
      }
    }
  };

  int buf = 0;
  copy_A(As0, t0);
  WRaw<G_PER_W> w0 = load_W(t0);
  WRaw<G_PER_W> w1;
  if (t0 + 1 < t1) w1 = load_W(t0 + 1);
  cp_async_wait0();
  decode_B(Bs0, w0);
  fence_proxy_async();
  __syncthreads();

  for (int t = t0; t < t1; ++t) {
    WRaw<G_PER_W> w2;
    if (t + 1 < t1) copy_A((buf ^ 1) ? As1 : As0, t + 1);
    if (t + 2 < t1) w2 = load_W(t + 2);

    __nv_bfloat16* As = buf ? As1 : As0;
    __nv_bfloat16* Bs = buf ? Bs1 : Bs0;
    __nv_bfloat16* As_wg = As + wg * 64 * 64;

    warpgroup_arrive();
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      __nv_bfloat16* Bs_nt = Bs + nt * 64 * 64;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        wgmma_m64n64k16(acc[nt], make_desc_sw128(As_wg, s), make_desc_sw128(Bs_nt, s));
      }
    }
    warpgroup_commit();

    if (t + 1 < t1) {
      decode_B((buf ^ 1) ? Bs1 : Bs0, w1);
      w1 = w2;
      cp_async_wait0();
      fence_proxy_async();
      warpgroup_wait0();
      __syncthreads();
      buf ^= 1;
    } else {
      warpgroup_wait0();
    }
  }

#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    const int n_base = n0 + nt * 64;
#pragma unroll
    for (int g8 = 0; g8 < 8; ++g8) {
      int n = n_base + g8 * 8 + 2 * q;
      if (n >= N) break;
      int mr0 = m0 + wg * 64 + warp * 16 + r, mr1 = mr0 + 8;
      float* a = &acc[nt][g8 * 4];
      if (sk == 0 && esc.ptr != nullptr) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const int i0 = __ldg(esc.ptr + n + c), i1 = __ldg(esc.ptr + n + c + 1);
          for (int i = i0; i < i1; ++i) {
            const int k = esc.k[i];
            const float dv = __bfloat162float(esc.val[i]) - __bfloat162float(esc.clamp[i]);
            if (mr0 < M) a[c] = fmaf(__bfloat162float(__ldg(&X[(size_t)mr0 * K + k])), dv, a[c]);
            if (mr1 < M) a[2 + c] = fmaf(__bfloat162float(__ldg(&X[(size_t)mr1 * K + k])), dv, a[2 + c]);
          }
        }
      }
      if constexpr (SPLITK) {
        float* C = (float*)C_out + ((size_t)sk * M) * N;
        if (mr0 < M) *(float2*)&C[(size_t)mr0 * N + n] = make_float2(a[0], a[1]);
        if (mr1 < M) *(float2*)&C[(size_t)mr1 * N + n] = make_float2(a[2], a[3]);
      } else {
        __nv_bfloat16* C = (__nv_bfloat16*)C_out;
        if (mr0 < M) *(__nv_bfloat162*)&C[(size_t)mr0 * N + n] = __floats2bfloat162_rn(a[0], a[1]);
        if (mr1 < M) *(__nv_bfloat162*)&C[(size_t)mr1 * N + n] = __floats2bfloat162_rn(a[2], a[3]);
      }
    }
  }
}

// Like-for-like 2-stage cp.async BF16 WGMMA
template <int WG, int N_TILES, bool SPLITK>
__global__ void __launch_bounds__(WG * 128)
wgmma_bf16_k(const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
             void* __restrict__ C_out, int M, int N, int K, int split_k) {
  constexpr int BM = WG * 64, BN = N_TILES * 64;
  constexpr int A_ELEMS = BM * 64, B_ELEMS = BN * 64;
  extern __shared__ __align__(1024) __nv_bfloat16 smem[];
  __nv_bfloat16* As0 = smem;
  __nv_bfloat16* Bs0 = smem + A_ELEMS;
  __nv_bfloat16* As1 = smem + A_ELEMS + B_ELEMS;
  __nv_bfloat16* Bs1 = smem + 2 * A_ELEMS + B_ELEMS;

  const int tid = threadIdx.x;
  const int wg = tid >> 7, wg_tid = tid & 127;
  const int warp = wg_tid >> 5, lane = wg_tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, sk = blockIdx.z;
  const int T = K / 64;
  const int t0 = (sk * T) / split_k, t1 = ((sk + 1) * T) / split_k;
  if (t0 >= t1) return;

  float acc[N_TILES][32];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[nt][i] = 0.f;

  auto copy_AB = [&](__nv_bfloat16* As, __nv_bfloat16* Bs, int t) {
    const int k_base = t * 64;
    for (int i = tid; i < BM * 8; i += WG * 128) {
      int row = i >> 3, col = (i & 7) * 8;
      int gm = m0 + row;
      const void* gptr = (gm < M) ? (const void*)&X[(size_t)gm * K + k_base + col] : (const void*)X;
      cp_async_16(&As[swiz64(row, col)], gptr, (gm < M) ? 16 : 0);
    }
    for (int i = tid; i < BN * 8; i += WG * 128) {
      int row = i >> 3, col = (i & 7) * 8;
      int gn = n0 + row;
      const void* gptr = (gn < N) ? (const void*)&W[(size_t)gn * K + k_base + col] : (const void*)W;
      cp_async_16(&Bs[swiz64(row, col)], gptr, (gn < N) ? 16 : 0);
    }
    cp_async_commit();
  };

  int buf = 0;
  copy_AB(As0, Bs0, t0);
  cp_async_wait0();
  fence_proxy_async();
  __syncthreads();

  for (int t = t0; t < t1; ++t) {
    if (t + 1 < t1) copy_AB((buf ^ 1) ? As1 : As0, (buf ^ 1) ? Bs1 : Bs0, t + 1);
    __nv_bfloat16* As_wg = (buf ? As1 : As0) + wg * 64 * 64;
    __nv_bfloat16* Bs = buf ? Bs1 : Bs0;

    warpgroup_arrive();
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      __nv_bfloat16* Bs_nt = Bs + nt * 64 * 64;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        wgmma_m64n64k16(acc[nt], make_desc_sw128(As_wg, s), make_desc_sw128(Bs_nt, s));
      }
    }
    warpgroup_commit();

    if (t + 1 < t1) {
      cp_async_wait0();
      fence_proxy_async();
      warpgroup_wait0();
      __syncthreads();
      buf ^= 1;
    } else {
      warpgroup_wait0();
    }
  }

#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt) {
    const int n_base = n0 + nt * 64;
#pragma unroll
    for (int g8 = 0; g8 < 8; ++g8) {
      int n = n_base + g8 * 8 + 2 * q;
      if (n >= N) break;
      int mr0 = m0 + wg * 64 + warp * 16 + r, mr1 = mr0 + 8;
      float* a = &acc[nt][g8 * 4];
      if constexpr (SPLITK) {
        float* C = (float*)C_out + ((size_t)sk * M) * N;
        if (mr0 < M) *(float2*)&C[(size_t)mr0 * N + n] = make_float2(a[0], a[1]);
        if (mr1 < M) *(float2*)&C[(size_t)mr1 * N + n] = make_float2(a[2], a[3]);
      } else {
        __nv_bfloat16* C = (__nv_bfloat16*)C_out;
        if (mr0 < M) *(__nv_bfloat162*)&C[(size_t)mr0 * N + n] = __floats2bfloat162_rn(a[0], a[1]);
        if (mr1 < M) *(__nv_bfloat162*)&C[(size_t)mr1 * N + n] = __floats2bfloat162_rn(a[2], a[3]);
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

template <int WG, int NT, bool SPLITK>
void launch_wg(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
               torch::Tensor C, torch::Tensor WS, int64_t M, int64_t N, int64_t K, int64_t split_k, Esc es) {
  constexpr int BM = WG * 64, BN = NT * 64;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, (int)split_k);
  size_t smem = (size_t)2 * (BM * 64 + BN * 64) * 2;
  auto kern = wgmma_df11_k<WG, NT, SPLITK>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WG * 128, smem, stream>>>(
      (const __nv_bfloat16*)X.data_ptr(), SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(),
      BASE.data_ptr<uint8_t>(), out_ptr, (int)M, (int)N, (int)K, (int)split_k, es);
  if constexpr (SPLITK) {
    int MN = (int)(M * N), n4 = (MN + 3) / 4;
    splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(
        WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

void wgmma_df11_mm(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                   torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K,
                   int64_t wg, int64_t nt, int64_t split_k,
                   torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp) {
  int64_t M = X.size(0);
  Esc es = make_esc(esc_ptr, esc_k, esc_val, esc_clamp);
  #define DISP_SK(WG_, NT_) \
    if (split_k > 1) launch_wg<WG_, NT_, true>(X, SM, OFF, BASE, C, WS, M, N, K, split_k, es); \
    else launch_wg<WG_, NT_, false>(X, SM, OFF, BASE, C, WS, M, N, K, 1, es);
  if (wg == 1 && nt == 1) { DISP_SK(1, 1) }
  else if (wg == 1 && nt == 2) { DISP_SK(1, 2) }
  else if (wg == 2 && nt == 1) { DISP_SK(2, 1) }
  else { DISP_SK(2, 2) }
  #undef DISP_SK
}

template <int WG, int NT, bool SPLITK>
void launch_bf(torch::Tensor X, torch::Tensor W, torch::Tensor C, torch::Tensor WS,
               int64_t M, int64_t N, int64_t K, int64_t split_k) {
  constexpr int BM = WG * 64, BN = NT * 64;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, (int)split_k);
  size_t smem = (size_t)2 * (BM * 64 + BN * 64) * 2;
  auto kern = wgmma_bf16_k<WG, NT, SPLITK>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WG * 128, smem, stream>>>(
      (const __nv_bfloat16*)X.data_ptr(), (const __nv_bfloat16*)W.data_ptr(),
      out_ptr, (int)M, (int)N, (int)K, (int)split_k);
  if constexpr (SPLITK) {
    int MN = (int)(M * N), n4 = (MN + 3) / 4;
    splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(
        WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

void wgmma_bf16_mm(torch::Tensor X, torch::Tensor W, torch::Tensor C, torch::Tensor WS,
                   int64_t N, int64_t K, int64_t wg, int64_t nt, int64_t split_k) {
  int64_t M = X.size(0);
  #define DISP_SK(WG_, NT_) \
    if (split_k > 1) launch_bf<WG_, NT_, true>(X, W, C, WS, M, N, K, split_k); \
    else launch_bf<WG_, NT_, false>(X, W, C, WS, M, N, K, 1);
  if (wg == 2 && nt == 1) { DISP_SK(2, 1) }
  else { DISP_SK(2, 2) }
  #undef DISP_SK
}
'''

CPP_SRC = """
void wgmma_df11_mm(torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                   torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K,
                   int64_t wg, int64_t nt, int64_t split_k,
                   torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);
void wgmma_bf16_mm(torch::Tensor X, torch::Tensor W, torch::Tensor C, torch::Tensor WS,
                   int64_t N, int64_t K, int64_t wg, int64_t nt, int64_t split_k);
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

def encode_dense(W):
    import torch
    N, K = W.shape
    u = W.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    ex = (u >> 7) & 0xFF
    eb = ex.view(N, K // 64, 64)
    base = (eb.amax(-1) - 15).clamp(min=0)
    d = eb - base[..., None]
    mask = (d < 0).view(N, K)
    cnt = mask.sum(-1).to(torch.int32)
    d = d.clamp(0, 15).view(N, K)
    sm = ((u >> 8) & 0x80) | (u & 0x7F)
    SM = to_frag_2d(sm).to(torch.uint8)
    df = to_frag_2d(d)
    OFF = ((df[..., 0::2] & 0xF) | ((df[..., 1::2] & 0xF) << 4)).to(torch.uint8)
    BASE = base.view(N // 8, 8, K // 64).permute(0, 2, 1).contiguous().to(torch.uint8)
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
    return SM, OFF, BASE, esc

@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1200, memory=131072)
def run():
    import glob
    import torch
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline

    VOL.reload()
    ext = load_inline("eka_wgmma_df11_v2", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["wgmma_df11_mm", "wgmma_bf16_mm"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"], verbose=True)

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
    lm_head = load("output_layer.weight").contiguous()

    M = 100
    torch.manual_seed(0)
    ws = torch.empty(16 * 128 * 10304, dtype=torch.float32, device="cuda")

    for name, W in (("w_in", w_in), ("w_out", w_out), ("mamba_in", mamba_in), ("lm_head", lm_head)):
        N, K = W.shape
        SM, OFF, BASE, esc = encode_dense(W)
        X = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
        ref_cb = torch.nn.functional.linear(X, W)
        t_cb = bench_fn(lambda: torch.nn.functional.linear(X, W))

        bf_best = (1e9,)
        df_best = (1e9,)
        for wg, nt in ((2, 1), (2, 2), (1, 1), (1, 2)):
            for sk in (1, 2, 3, 4, 6, 8, 12):
                if sk > K // 64 or (sk > 1 and sk * M * N > ws.numel()):
                    continue
                C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
                t_d = bench_fn(lambda: ext.wgmma_df11_mm(
                    X, SM, OFF, BASE, C, ws, N, K, wg, nt, sk,
                    esc["ptr"], esc["k"], esc["val"], esc["clamp"]))
                if t_d < df_best[0]:
                    df_best = (t_d, wg, nt, sk)
                if wg == 2:
                    t_b = bench_fn(lambda: ext.wgmma_bf16_mm(X, W, C, ws, N, K, wg, nt, sk))
                    if t_b < bf_best[0]:
                        bf_best = (t_b, wg, nt, sk)

        C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        ext.wgmma_df11_mm(X, SM, OFF, BASE, C, ws, N, K, df_best[1], df_best[2], df_best[3],
                          esc["ptr"], esc["k"], esc["val"], esc["clamp"])
        torch.cuda.synchronize()
        eq = float((C == ref_cb).float().mean())
        print("%-10s [%6d,%5d] | cuBLAS %6.2f us | WGMMA-BF16 %6.2f us [wg=%d nt=%d sk=%d] | "
              "WGMMA-DF11 %6.2f us [wg=%d nt=%d sk=%d] | eq_cb %.2f%%" % (
                  name, N, K, t_cb * 1000, bf_best[0] * 1000, bf_best[1], bf_best[2], bf_best[3],
                  df_best[0] * 1000, df_best[1], df_best[2], df_best[3], 100 * eq), flush=True)

@app.local_entrypoint()
def main():
    run.remote()
