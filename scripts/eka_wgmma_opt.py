"""eka_wgmma_opt.py -- Test pipelined Hopper WGMMA (warpgroup_wait1 + TMA 2D + m64n32/n64/n128)
for BF16 and DF11 dense matmuls at M=100 vs cuBLAS.
Run CPU compile check: modal run scripts/eka_wgmma_opt.py::check_compile
Run H100 benchmark:    modal run scripts/eka_wgmma_opt.py::main
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", "ninja",
                      extra_index_url="https://download.pytorch.org/whl/cu129")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0a"}))
app = modal.App("eka1-wgmma-opt")

CUDA_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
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
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;"); }
__device__ __forceinline__ void cp_async_wait2() { asm volatile("cp.async.wait_group 2;"); }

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
__device__ __forceinline__ void warpgroup_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, int cnt) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s), "r"(cnt));
}
__device__ __forceinline__ void fence_mbarrier_init() {
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__device__ __forceinline__ void mbarrier_arrive_expect_tx(uint64_t* bar, uint32_t tx) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(bar);
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(s), "r"(tx) : "memory");
}
__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, int phase) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(bar);
  asm volatile(
    "{\n.reg .pred p;\nwait_mb:\n"
    "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
    "@!p bra wait_mb;\n}\n" :: "r"(s), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_load_2d(void* smem, const CUtensorMap* tmap, int c0, int c1, uint64_t* bar) {
  uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem);
  uint32_t mb  = (uint32_t)__cvta_generic_to_shared(bar);
  asm volatile(
    "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
    :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(mb) : "memory");
}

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

// 1) TMA 2D + mbarrier + 3-stage BF16 WGMMA with warpgroup_wait1() pipelining!
//    Each stage: BM*64*2 + BN*64*2 bytes (1024-aligned). 3 stages for nt=2 = 96KB -> 2 CTAs/SM!
template <int WG, int N_TILES, int STAGES, bool SPLITK>
__global__ void __launch_bounds__(WG * 128)
wgmma_tma_bf16_k(const __grid_constant__ CUtensorMap tmapA,
                 const __grid_constant__ CUtensorMap tmapB,
                 void* __restrict__ C_out, int M, int N, int K, int split_k) {
  constexpr int BM = WG * 64, BN = N_TILES * 64;
  constexpr int A_ELEMS = BM * 64, B_ELEMS = BN * 64;
  constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;
  constexpr uint32_t TX_BYTES = (uint32_t)(STAGE_ELEMS * 2);
  extern __shared__ __align__(1024) __nv_bfloat16 smem[];
  __shared__ uint64_t bars[STAGES];

  const int tid = threadIdx.x;
  const int wg = tid >> 7, wg_tid = tid & 127;
  const int warp = wg_tid >> 5, lane = wg_tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, sk = blockIdx.z;
  const int T = K / 64;
  const int t0 = (sk * T) / split_k, t1 = ((sk + 1) * T) / split_k;
  if (t0 >= t1) return;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&bars[s], 1);
  }
  fence_mbarrier_init();
  __syncthreads();

  float acc[N_TILES][32];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[nt][i] = 0.f;

  auto issue_tma = [&](int st, int t) {
    if (tid == 0) {
      __nv_bfloat16* As = smem + st * STAGE_ELEMS;
      __nv_bfloat16* Bs = As + A_ELEMS;
      mbarrier_arrive_expect_tx(&bars[st], TX_BYTES);
      tma_load_2d(As, &tmapA, t * 64, m0, &bars[st]);
      tma_load_2d(Bs, &tmapB, t * 64, n0, &bars[st]);
    }
  };

  int n_pre = min(STAGES - 2, t1 - t0);
  for (int i = 0; i < n_pre; ++i) issue_tma(i, t0 + i);

  int st = 0, phase = 0;
  for (int t = t0; t < t1; ++t) {
    int t_next = t + n_pre;
    if (t_next < t1) {
      int st_next = st + n_pre;
      if (st_next >= STAGES) st_next -= STAGES;
      issue_tma(st_next, t_next);
    }

    if (tid == 0) mbarrier_wait(&bars[st], phase);
    __syncthreads();

    __nv_bfloat16* As_wg = smem + st * STAGE_ELEMS + wg * 64 * 64;
    __nv_bfloat16* Bs_base = smem + st * STAGE_ELEMS + A_ELEMS;

    warpgroup_arrive();
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
      __nv_bfloat16* Bs_nt = Bs_base + nt * 64 * 64;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        wgmma_m64n64k16(acc[nt], make_desc_sw128(As_wg, s), make_desc_sw128(Bs_nt, s));
      }
    }
    warpgroup_commit();
    // With STAGES >= 3, stage (st + n_pre) was last read at t - 1 (when n_pre == STAGES - 1 >= 2),
    // so waiting on group 1 guarantees t - 1 finished while t stays in flight!
    warpgroup_wait1();
    __syncthreads();
    if (++st == STAGES) { st = 0; phase ^= 1; }
  }
  warpgroup_wait0();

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

// 1b) Persistent Stream-K TMA BF16 WGMMA (grid = min(132, total), zero wave quantization, single launch)
template <int WG, int N_TILES, int STAGES>
__global__ void __launch_bounds__(WG * 128)
wgmma_tma_bf16_sk_k(const __grid_constant__ CUtensorMap tmapA,
                    const __grid_constant__ CUtensorMap tmapB,
                    __nv_bfloat16* __restrict__ C,
                    float* __restrict__ WS, int* __restrict__ bar,
                    int M, int N, int K, int P) {
  constexpr int BM = WG * 64, BN = N_TILES * 64;
  constexpr int A_ELEMS = BM * 64, B_ELEMS = BN * 64;
  constexpr int STAGE_ELEMS = A_ELEMS + B_ELEMS;
  constexpr uint32_t TX_BYTES = (uint32_t)(STAGE_ELEMS * 2);
  extern __shared__ __align__(1024) __nv_bfloat16 smem[];
  __shared__ uint64_t bars[STAGES];
  __shared__ int done_prev_s;

  const int tid = threadIdx.x;
  const int wg = tid >> 7, wg_tid = tid & 127;
  const int warp = wg_tid >> 5, lane = wg_tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int m0 = 0; // M <= 128 (BM = 128)
  const int cta = blockIdx.x;
  const int N_tiles = (N + BN - 1) / BN;
  const int T = K / 64;
  const size_t total = (size_t)N_tiles * T;
  const size_t start = ((size_t)cta * total) / P;
  const size_t end = ((size_t)(cta + 1) * total) / P;
  if (start >= end) return;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&bars[s], 1);
  }
  fence_mbarrier_init();
  __syncthreads();

  auto issue_tma = [&](int st, int t, int n0) {
    if (tid == 0) {
      __nv_bfloat16* As = smem + st * STAGE_ELEMS;
      __nv_bfloat16* Bs = As + A_ELEMS;
      mbarrier_arrive_expect_tx(&bars[st], TX_BYTES);
      tma_load_2d(As, &tmapA, t * 64, m0, &bars[st]);
      tma_load_2d(Bs, &tmapB, t * 64, n0, &bars[st]);
    }
  };

  uint32_t wr = 0, rd = 0;
  size_t iter = start;
  while (iter < end) {
    const int ntile = (int)(iter / T);
    const int t0 = (int)(iter - (size_t)ntile * T);
    const int rem = (int)(end - iter);
    const int t1 = min(T, t0 + rem);
    const int n0 = ntile * BN;

    float acc[N_TILES][32];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
      for (int i = 0; i < 32; ++i) acc[nt][i] = 0.f;

    const int n_pre = min(STAGES - 2, t1 - t0);
    for (int i = 0; i < n_pre; ++i) {
      issue_tma((int)(wr % STAGES), t0 + i, n0);
      wr++;
    }

    for (int t = t0; t < t1; ++t) {
      if (t + n_pre < t1) {
        issue_tma((int)(wr % STAGES), t + n_pre, n0);
        wr++;
      }
      const int st = (int)(rd % STAGES);
      const int ph = (int)((rd / STAGES) & 1u);
      rd++;
      if (tid == 0) mbarrier_wait(&bars[st], ph);
      __syncthreads();

      __nv_bfloat16* As_wg = smem + st * STAGE_ELEMS + wg * 64 * 64;
      __nv_bfloat16* Bs_base = smem + st * STAGE_ELEMS + A_ELEMS;

      warpgroup_arrive();
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        __nv_bfloat16* Bs_nt = Bs_base + nt * 64 * 64;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          wgmma_m64n64k16(acc[nt], make_desc_sw128(As_wg, s), make_desc_sw128(Bs_nt, s));
        }
      }
      warpgroup_commit();
      warpgroup_wait1();
      __syncthreads();
    }
    warpgroup_wait0();
    __syncthreads();

    if (t0 == 0 && t1 == T) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const int n_base = n0 + nt * 64;
#pragma unroll
        for (int g8 = 0; g8 < 8; ++g8) {
          int n = n_base + g8 * 8 + 2 * q;
          if (n >= N) break;
          int mr0 = wg * 64 + warp * 16 + r, mr1 = mr0 + 8;
          float* a = &acc[nt][g8 * 4];
          if (mr0 < M) *(__nv_bfloat162*)&C[(size_t)mr0 * N + n] = __floats2bfloat162_rn(a[0], a[1]);
          if (mr1 < M) *(__nv_bfloat162*)&C[(size_t)mr1 * N + n] = __floats2bfloat162_rn(a[2], a[3]);
        }
      }
    } else {
      const size_t tile_start = (size_t)ntile * T, tile_end = tile_start + T;
      const int c0 = (int)(((tile_start + 1) * P - 1) / total);
      const int c1 = (int)((tile_end * P - 1) / total);
      const int k_parts = c1 - c0 + 1;
      const int my_slot = cta * 2 + ((iter > start) ? 1 : 0);
      float* WSp = WS + (size_t)my_slot * (BM * BN);
      // Store my partial in row-major (BM x BN) inside WSp
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int g8 = 0; g8 < 8; ++g8) {
          int n_loc = nt * 64 + g8 * 8 + 2 * q;
          int mr0 = wg * 64 + warp * 16 + r, mr1 = mr0 + 8;
          float* a = &acc[nt][g8 * 4];
          if (mr0 < M) *(float2*)&WSp[(size_t)mr0 * BN + n_loc] = make_float2(a[0], a[1]);
          if (mr1 < M) *(float2*)&WSp[(size_t)mr1 * BN + n_loc] = make_float2(a[2], a[3]);
        }
      }
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        done_prev_s = atomicAdd(&bar[ntile], 1);
      }
      __syncthreads();
      if (done_prev_s == k_parts - 1) {
        __threadfence();
        for (int i = tid; i < M * (BN / 2); i += WG * 128) {
          int mr = i / (BN / 2), n_loc = (i % (BN / 2)) * 2;
          int gn = n0 + n_loc;
          if (gn < N) {
            float s0 = 0.f, s1 = 0.f;
            for (int c = c0; c <= c1; ++c) {
              size_t cs = ((size_t)c * total) / P;
              int slot = c * 2 + ((tile_start > cs) ? 1 : 0);
              float2 v = *(const float2*)&WS[(size_t)slot * (BM * BN) + (size_t)mr * BN + n_loc];
              s0 += v.x; s1 += v.y;
            }
            *(__nv_bfloat162*)&C[(size_t)mr * N + gn] = __floats2bfloat162_rn(s0, s1);
          }
        }
        __syncthreads();
        if (tid == 0) bar[ntile] = 0;
      }
    }
    iter += (size_t)(t1 - t0);
  }
}

// 2) Pipelined 3-stage As + 2-stage Bs + 2-ahead ldg DF11 with TMA for A!
template <int GPW>
struct WRaw {
  uint4 sv[GPW];
  uint2 ov[GPW];
  uint32_t bb[GPW];
};

template <int WG, int N_TILES, int STAGES, bool SPLITK>
__global__ void __launch_bounds__(WG * 128)
wgmma_tma_df11_k(const __grid_constant__ CUtensorMap tmapA,
                 const __nv_bfloat16* __restrict__ X,
                 const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
                 const uint8_t* __restrict__ BASE,
                 void* __restrict__ C_out, int M, int N, int K, int split_k, Esc esc) {
  constexpr int BM = WG * 64, BN = N_TILES * 64;
  constexpr int A_ELEMS = BM * 64, B_ELEMS = BN * 64;
  extern __shared__ __align__(1024) __nv_bfloat16 smem[];
  __nv_bfloat16* Bs0 = smem;
  __nv_bfloat16* Bs1 = smem + B_ELEMS;
  __nv_bfloat16* As_ring = smem + 2 * B_ELEMS;
  __shared__ uint64_t bars[STAGES];

  const int tid = threadIdx.x;
  const int wg = tid >> 7, wg_tid = tid & 127;
  const int warp = wg_tid >> 5, lane = wg_tid & 31;
  const int r = lane >> 2, q = lane & 3;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN, sk = blockIdx.z;
  const int G = N / 8, T = K / 64;
  const int t0 = (sk * T) / split_k, t1 = ((sk + 1) * T) / split_k;
  if (t0 >= t1) return;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < STAGES; ++s) mbarrier_init(&bars[s], 1);
  }
  fence_mbarrier_init();
  __syncthreads();

  float acc[N_TILES][32];
#pragma unroll
  for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[nt][i] = 0.f;

  constexpr int TOTAL_W = WG * 4;
  constexpr int G_PER_W = (BN / 8) / TOTAL_W;
  const int my_warp = tid >> 5;
  const int g_base = (n0 / 8) + my_warp * G_PER_W;

  auto issue_A = [&](int st, int t) {
    if (tid == 0) {
      mbarrier_arrive_expect_tx(&bars[st], (uint32_t)(A_ELEMS * 2));
      tma_load_2d(As_ring + st * A_ELEMS, &tmapA, t * 64, m0, &bars[st]);
    }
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

  int n_pre = min(STAGES - 2, t1 - t0);
  for (int i = 0; i < n_pre; ++i) issue_A(i, t0 + i);
  WRaw<G_PER_W> w0 = load_W(t0);
  WRaw<G_PER_W> w1;
  if (t0 + 1 < t1) w1 = load_W(t0 + 1);

  decode_B(Bs0, w0);
  fence_proxy_async();
  if (tid == 0) mbarrier_wait(&bars[0], 0);
  __syncthreads();

  int st = 0, phase = 0, buf = 0;
  for (int t = t0; t < t1; ++t) {
    int t_next = t + n_pre;
    if (t_next < t1) {
      int st_next = st + n_pre;
      if (st_next >= STAGES) st_next -= STAGES;
      issue_A(st_next, t_next);
    }
    WRaw<G_PER_W> w2;
    if (t + 2 < t1) w2 = load_W(t + 2);

    __nv_bfloat16* As_wg = As_ring + st * A_ELEMS + wg * 64 * 64;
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
      decode_B((buf ^ 1) ? Bs1 : Bs0, w1);
      w1 = w2;
      fence_proxy_async();
      int st1 = st + 1, ph1 = phase;
      if (st1 == STAGES) { st1 = 0; ph1 ^= 1; }
      if (tid == 0) mbarrier_wait(&bars[st1], ph1);
      warpgroup_wait1();
      __syncthreads();
      st = st1; phase = ph1; buf ^= 1;
    } else {
      warpgroup_wait0();
    }
  }
  warpgroup_wait0();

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

static void make_tmap_2d(CUtensorMap* out, const void* ptr, int MN, int K, int B_MN) {
  uint64_t gdim[2] = {(uint64_t)K, (uint64_t)MN};
  uint64_t gstride[1] = {(uint64_t)K * 2};
  uint32_t bdim[2] = {64u, (uint32_t)B_MN};
  uint32_t estr[2] = {1u, 1u};
  CUresult res = cuTensorMapEncodeTiled(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, gdim, gstride, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
}

torch::Tensor make_tmap(torch::Tensor T, int64_t b_mn) {
  auto out = torch::empty({(int64_t)sizeof(CUtensorMap)}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  make_tmap_2d((CUtensorMap*)out.data_ptr(), T.data_ptr(), (int)T.size(0), (int)T.size(1), (int)b_mn);
  return out;
}

template <int WG, int NT, int STAGES, bool SPLITK>
void launch_tma_bf(const CUtensorMap& mA, const CUtensorMap& mB, torch::Tensor C, torch::Tensor WS,
                   int64_t M, int64_t N, int64_t K, int64_t split_k) {
  constexpr int BM = WG * 64, BN = NT * 64;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, (int)split_k);
  size_t smem = (size_t)STAGES * (BM * 64 + BN * 64) * 2;
  auto kern = wgmma_tma_bf16_k<WG, NT, STAGES, SPLITK>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WG * 128, smem, stream>>>(mA, mB, out_ptr, (int)M, (int)N, (int)K, (int)split_k);
  if constexpr (SPLITK) {
    int MN = (int)(M * N), n4 = (MN + 3) / 4;
    splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

void wgmma_tma_bf16(torch::Tensor tA, torch::Tensor tB, torch::Tensor C, torch::Tensor WS,
                    int64_t M, int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k) {
  const CUtensorMap& mA = *(const CUtensorMap*)tA.data_ptr();
  const CUtensorMap& mB = *(const CUtensorMap*)tB.data_ptr();
  if (nt == 2) {
    if (stages == 3) {
      if (split_k > 1) launch_tma_bf<2, 2, 3, true>(mA, mB, C, WS, M, N, K, split_k);
      else launch_tma_bf<2, 2, 3, false>(mA, mB, C, WS, M, N, K, 1);
    } else {
      if (split_k > 1) launch_tma_bf<2, 2, 4, true>(mA, mB, C, WS, M, N, K, split_k);
      else launch_tma_bf<2, 2, 4, false>(mA, mB, C, WS, M, N, K, 1);
    }
  } else {
    if (stages == 3) {
      if (split_k > 1) launch_tma_bf<2, 1, 3, true>(mA, mB, C, WS, M, N, K, split_k);
      else launch_tma_bf<2, 1, 3, false>(mA, mB, C, WS, M, N, K, 1);
    } else {
      if (split_k > 1) launch_tma_bf<2, 1, 4, true>(mA, mB, C, WS, M, N, K, split_k);
      else launch_tma_bf<2, 1, 4, false>(mA, mB, C, WS, M, N, K, 1);
    }
  }
}

template <int WG, int NT, int STAGES, bool SPLITK>
void launch_tma_df(const CUtensorMap& mA, torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                   torch::Tensor C, torch::Tensor WS, int64_t M, int64_t N, int64_t K, int64_t split_k, Esc es) {
  constexpr int BM = WG * 64, BN = NT * 64;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, (int)split_k);
  size_t smem = ((size_t)2 * BN * 64 + (size_t)STAGES * BM * 64) * 2;
  auto kern = wgmma_tma_df11_k<WG, NT, STAGES, SPLITK>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WG * 128, smem, stream>>>(
      mA, (const __nv_bfloat16*)X.data_ptr(), SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(),
      BASE.data_ptr<uint8_t>(), out_ptr, (int)M, (int)N, (int)K, (int)split_k, es);
  if constexpr (SPLITK) {
    int MN = (int)(M * N), n4 = (MN + 3) / 4;
    splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

void wgmma_tma_df11(torch::Tensor tA, torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                    torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k,
                    torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp) {
  int64_t M = X.size(0);
  const CUtensorMap& mA = *(const CUtensorMap*)tA.data_ptr();
  Esc es = make_esc(esc_ptr, esc_k, esc_val, esc_clamp);
  if (nt == 2) {
    if (stages == 3) {
      if (split_k > 1) launch_tma_df<2, 2, 3, true>(mA, X, SM, OFF, BASE, C, WS, M, N, K, split_k, es);
      else launch_tma_df<2, 2, 3, false>(mA, X, SM, OFF, BASE, C, WS, M, N, K, 1, es);
    } else {
      if (split_k > 1) launch_tma_df<2, 2, 4, true>(mA, X, SM, OFF, BASE, C, WS, M, N, K, split_k, es);
      else launch_tma_df<2, 2, 4, false>(mA, X, SM, OFF, BASE, C, WS, M, N, K, 1, es);
    }
  } else {
    if (stages == 3) {
      if (split_k > 1) launch_tma_df<2, 1, 3, true>(mA, X, SM, OFF, BASE, C, WS, M, N, K, split_k, es);
      else launch_tma_df<2, 1, 3, false>(mA, X, SM, OFF, BASE, C, WS, M, N, K, 1, es);
    } else {
      if (split_k > 1) launch_tma_df<2, 1, 4, true>(mA, X, SM, OFF, BASE, C, WS, M, N, K, split_k, es);
      else launch_tma_df<2, 1, 4, false>(mA, X, SM, OFF, BASE, C, WS, M, N, K, 1, es);
    }
  }
}

template <int WG, int NT, int STAGES>
void launch_tma_sk(const CUtensorMap& mA, const CUtensorMap& mB, torch::Tensor C, torch::Tensor WS, torch::Tensor bar,
                   int64_t M, int64_t N, int64_t K) {
  constexpr int BM = WG * 64, BN = NT * 64;
  int N_tiles = (int)((N + BN - 1) / BN), T = (int)(K / 64);
  int64_t total = (int64_t)N_tiles * T;
  int P = (int)std::min<int64_t>(132, total);
  size_t smem = (size_t)STAGES * (BM * 64 + BN * 64) * 2;
  auto kern = wgmma_tma_bf16_sk_k<WG, NT, STAGES>;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  kern<<<P, WG * 128, smem, stream>>>(
      mA, mB, (__nv_bfloat16*)C.data_ptr(), WS.data_ptr<float>(), bar.data_ptr<int>(),
      (int)M, (int)N, (int)K, P);
}

void wgmma_tma_bf16_sk(torch::Tensor tA, torch::Tensor tB, torch::Tensor C, torch::Tensor WS, torch::Tensor bar,
                       int64_t M, int64_t N, int64_t K, int64_t nt, int64_t stages) {
  const CUtensorMap& mA = *(const CUtensorMap*)tA.data_ptr();
  const CUtensorMap& mB = *(const CUtensorMap*)tB.data_ptr();
  if (nt == 2) {
    if (stages == 3) launch_tma_sk<2, 2, 3>(mA, mB, C, WS, bar, M, N, K);
    else launch_tma_sk<2, 2, 4>(mA, mB, C, WS, bar, M, N, K);
  } else {
    if (stages == 3) launch_tma_sk<2, 1, 3>(mA, mB, C, WS, bar, M, N, K);
    else launch_tma_sk<2, 1, 4>(mA, mB, C, WS, bar, M, N, K);
  }
}
'''

CPP_SRC = """
torch::Tensor make_tmap(torch::Tensor T, int64_t b_mn);
void wgmma_tma_bf16(torch::Tensor tA, torch::Tensor tB, torch::Tensor C, torch::Tensor WS,
                    int64_t M, int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k);
void wgmma_tma_df11(torch::Tensor tA, torch::Tensor X, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                    torch::Tensor C, torch::Tensor WS, int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k,
                    torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);
void wgmma_tma_bf16_sk(torch::Tensor tA, torch::Tensor tB, torch::Tensor C, torch::Tensor WS, torch::Tensor bar,
                       int64_t M, int64_t N, int64_t K, int64_t nt, int64_t stages);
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

@app.function(image=image, timeout=300)
def compile_only():
    import subprocess
    cu = "/tmp/tma_test.cu"
    src = CUDA_SRC.replace("#include <torch/extension.h>\n", "").replace("#include <ATen/cuda/CUDAContext.h>\n", "")
    src = src.replace("torch::Tensor make_tmap", "//")
    # Compile via torch.utils.cpp_extension dry run or just load_inline? Wait: load_inline works on CPU too!
    from torch.utils.cpp_extension import load_inline
    ext = load_inline("eka_wgmma_opt_cpu", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["make_tmap", "wgmma_tma_bf16", "wgmma_tma_df11"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                      extra_ldflags=["-lcuda"], verbose=True)
    print("CPU COMPILE OK:", dir(ext), flush=True)

@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1200, memory=131072)
def run():
    import glob
    import torch
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline

    VOL.reload()
    ext = load_inline("eka_wgmma_opt", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["make_tmap", "wgmma_tma_bf16", "wgmma_tma_df11", "wgmma_tma_bf16_sk"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                      extra_ldflags=["-lcuda"], verbose=False)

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
    mla_qkv_a = torch.randn(832, 2688, dtype=torch.bfloat16, device="cuda") * 0.02
    mla_qb    = torch.randn(6144, 512, dtype=torch.bfloat16, device="cuda") * 0.02
    mla_o     = torch.randn(2688, 4096, dtype=torch.bfloat16, device="cuda") * 0.02
    lm_head = load("output_layer.weight").contiguous()

    M = 100
    torch.manual_seed(0)
    ws = torch.empty(16 * 128 * 10304, dtype=torch.float32, device="cuda")
    bar = torch.zeros(4096, dtype=torch.int32, device="cuda")

    for name, W in (("w_in", w_in), ("w_out", w_out), ("mamba_in", mamba_in), ("mamba_out", mamba_out),
                    ("mla_qkv_a", mla_qkv_a), ("mla_qb", mla_qb), ("mla_o", mla_o), ("lm_head", lm_head)):
        N, K = W.shape
        X = (torch.randn(M, K, device="cuda") * 0.5).to(torch.bfloat16)
        tA = ext.make_tmap(X, 128)
        tB1 = ext.make_tmap(W, 64)
        tB2 = ext.make_tmap(W, 128)
        ref_cb = torch.nn.functional.linear(X, W)
        t_cb = bench_fn(lambda: torch.nn.functional.linear(X, W))

        bf_best = (1e9,)
        sk_best = (1e9,)
        for nt, tB in ((1, tB1), (2, tB2)):
            for stages in (3, 4):
                C = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
                t_s = bench_fn(lambda: ext.wgmma_tma_bf16_sk(tA, tB, C, ws, bar, M, N, K, nt, stages))
                if t_s < sk_best[0]:
                    sk_best = (t_s, nt, stages)
                for sk in (1, 2, 3, 4, 6, 8, 12):
                    if sk > K // 64 or (sk > 1 and sk * M * N > ws.numel()):
                        continue
                    t_b = bench_fn(lambda: ext.wgmma_tma_bf16(tA, tB, C, ws, M, N, K, nt, stages, sk))
                    if t_b < bf_best[0]:
                        bf_best = (t_b, nt, stages, sk)

        C_b = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        ext.wgmma_tma_bf16(tA, tB2 if bf_best[1] == 2 else tB1, C_b, ws, M, N, K, bf_best[1], bf_best[2], bf_best[3])
        C_s = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        ext.wgmma_tma_bf16_sk(tA, tB2 if sk_best[1] == 2 else tB1, C_s, ws, bar, M, N, K, sk_best[1], sk_best[2])
        torch.cuda.synchronize()
        eq_b = float((C_b == ref_cb).float().mean())
        eq_s = float((C_s == ref_cb).float().mean())
        print("%-10s [%6d,%5d] | cuBLAS %6.2f us | TMA-BF16 %6.2f us [nt=%d st=%d sk=%d eq=%.1f%%] | "
              "TMA-SK %6.2f us [nt=%d st=%d eq=%.1f%%]" % (
                  name, N, K, t_cb * 1000,
                  bf_best[0] * 1000, bf_best[1], bf_best[2], bf_best[3], 100 * eq_b,
                  sk_best[0] * 1000, sk_best[1], sk_best[2], 100 * eq_s), flush=True)

@app.local_entrypoint()
def check_compile():
    compile_only.remote()

@app.local_entrypoint()
def main():
    run.remote()
