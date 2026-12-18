// Hopper (sm_90a) TMA 2D + WGMMA BF16 dense matmul kernel (selective shapes where TMA beats cuBLAS)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <dlfcn.h>
#include <stdint.h>

namespace {

using pfn_cuTensorMapEncodeTiled = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static pfn_cuTensorMapEncodeTiled get_encode_tiled() {
  static pfn_cuTensorMapEncodeTiled fn = nullptr;
  if (!fn) {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_GLOBAL);
    TORCH_CHECK(h != nullptr, "Failed to dlopen libcuda.so.1");
    fn = (pfn_cuTensorMapEncodeTiled)dlsym(h, "cuTensorMapEncodeTiled");
    TORCH_CHECK(fn != nullptr, "Failed to dlsym cuTensorMapEncodeTiled");
  }
  return fn;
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
__device__ __forceinline__ void fence_mbarrier_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, int cnt) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(bar);
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(s), "r"(cnt));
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

__global__ void dense_splitk_reduce_k(const float* __restrict__ P, __nv_bfloat16* __restrict__ C,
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

static void encode_tmap_2d(CUtensorMap* out, const void* ptr, int MN, int K, int B_MN) {
  uint64_t gdim[2] = {(uint64_t)K, (uint64_t)MN};
  uint64_t gstride[1] = {(uint64_t)K * 2};
  uint32_t bdim[2] = {64u, (uint32_t)B_MN};
  uint32_t estr[2] = {1u, 1u};
  CUresult res = get_encode_tiled()(
      out, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, gdim, gstride, bdim, estr,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(res == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)res);
}

template <int WG, int NT, int STAGES, bool SPLITK>
void launch_tma_bf(const CUtensorMap& mA, const CUtensorMap& mB, torch::Tensor C, torch::Tensor WS,
                   int64_t M, int64_t N, int64_t K, int64_t split_k) {
  constexpr int BM = WG * 64, BN = NT * 64;
  dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM, (int)split_k);
  size_t smem = (size_t)STAGES * (BM * 64 + BN * 64) * 2;
  auto kern = wgmma_tma_bf16_k<WG, NT, STAGES, SPLITK>;
  if (smem > 32 * 1024) cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  auto stream = at::cuda::getCurrentCUDAStream();
  void* out_ptr = SPLITK ? (void*)WS.data_ptr<float>() : (void*)C.data_ptr();
  kern<<<grid, WG * 128, smem, stream>>>(mA, mB, out_ptr, (int)M, (int)N, (int)K, (int)split_k);
  if constexpr (SPLITK) {
    int MN = (int)(M * N), n4 = (MN + 3) / 4;
    dense_splitk_reduce_k<<<(n4 + 255) / 256, 256, 0, stream>>>(WS.data_ptr<float>(), (__nv_bfloat16*)C.data_ptr(), MN, (int)split_k);
  }
}

} // namespace

torch::Tensor make_tmap(torch::Tensor W, int64_t b_mn) {
  auto out = torch::empty({(int64_t)sizeof(CUtensorMap)}, torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU));
  encode_tmap_2d((CUtensorMap*)out.data_ptr(), W.data_ptr(), (int)W.size(0), (int)W.size(1), (int)b_mn);
  return out;
}

torch::Tensor wgmma_tma_bf16_mm(torch::Tensor X, torch::Tensor W, torch::Tensor tB, torch::Tensor WS,
                                int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k) {
  if (X.dim() != 2 || !X.is_contiguous() || ((uintptr_t)X.data_ptr() & 15) != 0 ||
      X.size(0) < 32 || X.size(0) > 128) {
    return torch::matmul(X, W.t());
  }
  int64_t M = X.size(0);
  CUtensorMap mA;
  encode_tmap_2d(&mA, X.data_ptr(), (int)M, (int)K, 128);
  const CUtensorMap& mB = *(const CUtensorMap*)tB.data_ptr();
  auto C = torch::empty({M, N}, X.options());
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
  return C;
}
