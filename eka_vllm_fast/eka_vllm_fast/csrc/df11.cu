// DF11-style 12.1-bit lossless-exponent expert weights: decode-in-matmul kernels for EKA-1's routed MoE.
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

// Escapes: weights whose exponent is below their run's 16-value window are stored clamped to the window bottom; the
// exact values live in a per-row (CSR over E*N rows of the packed layout) list. ptr == nullptr: no escapes.
struct Esc {
  const int* ptr;                    // [E*N + 1]
  const int16_t* k;                  // column of each escape
  const __nv_bfloat16* val;          // true BF16 value
  const __nv_bfloat16* clamp;        // value the packed decode produces
};

// X rows: X[(sorted_id / xdiv) * K]; C rows: C[sorted_id * N]
// ACT: W rows are interleaved [gate_0, up_0, gate_1, up_1, ...]; each lane's column pair (2q, 2q+1) is one
// (gate, up) pair, so the epilogue writes act[id, j] = bf16(bf16(bf16(silu(bf16 g)) * bf16 u) * topk_w[id]) --
// the same roundings as silu_and_mul followed by the router-weight multiply -- and C has N/2 columns.
template <int MT, int WARPS, bool ACT>
__global__ void __launch_bounds__(WARPS * 32)
moe_df11(const __nv_bfloat16* __restrict__ X, int xdiv, const int* __restrict__ sorted_ids,
         const int* __restrict__ expert_ids, const int* __restrict__ ntpp, int num_valid,
         const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE,
         __nv_bfloat16* __restrict__ C, int N, int K, const float* __restrict__ topk_w, Esc esc) {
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
      if (esc.ptr != nullptr) {      // exact escapes: acc += a * (true - clamped), in FP32 before any rounding
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const size_t rowi = (size_t)e * N + n + c;
          const int i0 = __ldg(esc.ptr + rowi), i1 = __ldg(esc.ptr + rowi + 1);
          for (int i = i0; i < i1; ++i) {
            const int k = esc.k[i];
            const float tv = __bfloat162float(esc.val[i]), cv = __bfloat162float(esc.clamp[i]);
            const float a0 = __bfloat162float(As[(m * 16 + r) * KS + k]);
            const float a1 = __bfloat162float(As[(m * 16 + r + 8) * KS + k]);
            acc[gi][m][c] = fmaf(-a0, cv, fmaf(a0, tv, acc[gi][m][c]));
            acc[gi][m][2 + c] = fmaf(-a1, cv, fmaf(a1, tv, acc[gi][m][2 + c]));
          }
        }
      }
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

// write the exact values of escaped weights into an unpacked [E, N, K] tensor
__global__ void df11_fix_k(__nv_bfloat16* __restrict__ W, const int* __restrict__ ptr, const int16_t* __restrict__ ek,
                           const __nv_bfloat16* __restrict__ ev, int E, int N, int K, int interleaved) {
  const size_t rowi = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (rowi >= (size_t)E * N) return;
  const int e = (int)(rowi / N), n = (int)(rowi % N);
  const int nr = interleaved ? (n & 1) * (N / 2) + (n >> 1) : n;
  for (int i = ptr[rowi]; i < ptr[rowi + 1]; ++i) W[((size_t)e * N + nr) * K + ek[i]] = ev[i];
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

void df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W, int64_t E, int64_t N,
                 int64_t K, int64_t interleaved, torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val) {
  size_t total = (size_t)E * (N / 8) * (K / 64) * 32;
  int threads = 256;
  unsigned blocks = (unsigned)((total + threads - 1) / threads);
  auto stream = at::cuda::getCurrentCUDAStream();
  df11_unpack_k<<<blocks, threads, 0, stream>>>(SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(),
                                               BASE.data_ptr<uint8_t>(), (__nv_bfloat16*)W.data_ptr(), (int)E,
                                               (int)N, (int)K, (int)interleaved);
  if (esc_ptr.numel() > 0) {
    size_t rows = (size_t)E * N;
    df11_fix_k<<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(
        (__nv_bfloat16*)W.data_ptr(), esc_ptr.data_ptr<int>(), (const int16_t*)esc_k.data_ptr(),
        (const __nv_bfloat16*)esc_val.data_ptr(), (int)E, (int)N, (int)K, (int)interleaved);
  }
}

template <int MT, int WARPS, bool ACT = false>
void launch(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids, torch::Tensor ntpp,
            int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor C,
            int64_t N, int64_t K, Esc esc, const float* topk_w = nullptr) {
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
      BASE.data_ptr<uint8_t>(), (__nv_bfloat16*)C.data_ptr(), (int)N, (int)K, topk_w, esc);
}

void moe_df11_mm_act(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                     torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                     torch::Tensor C, int64_t N, int64_t K, torch::Tensor topk_w, torch::Tensor esc_ptr,
                     torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp) {
  launch<1, 8, true>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K,
                     make_esc(esc_ptr, esc_k, esc_val, esc_clamp), topk_w.data_ptr<float>());
}

void moe_df11_mm(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids,
                 torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                 torch::Tensor C, int64_t N, int64_t K, int64_t mt, int64_t warps, torch::Tensor esc_ptr,
                 torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp) {
  Esc es = make_esc(esc_ptr, esc_k, esc_val, esc_clamp);
  if (mt == 1) { if (warps == 8) launch<1, 8>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K, es);
                 else launch<1, 4>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K, es); }
  else { if (warps == 8) launch<2, 8>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K, es);
         else launch<2, 4>(X, xdiv, sorted_ids, expert_ids, ntpp, num_valid, SM, OFF, BASE, C, N, K, es); }
}

template <typename TIdx>
__global__ void embed_df11_gather_k(
    const TIdx* __restrict__ ids,
    const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE,
    const int* __restrict__ esc_ptr, const int16_t* __restrict__ esc_k, const __nv_bfloat16* __restrict__ esc_val,
    __nv_bfloat16* __restrict__ out, int64_t N, int K) {
  const int m = blockIdx.x;
  const int64_t row = (int64_t)ids[m];
  const int K2 = K >> 1, G64 = K >> 6;
  __nv_bfloat16* dst = out + (size_t)m * K;
  if (row < 0 || row >= N) {
    for (int pair = threadIdx.x; pair < K2; pair += blockDim.x) {
      *(uint32_t*)(dst + pair * 2) = 0u;
    }
    return;
  }
  const uint8_t* sm_r = SM + (size_t)row * K;
  const uint8_t* off_r = OFF + (size_t)row * K2;
  const uint8_t* base_r = BASE + (size_t)row * G64;

  for (int pair = threadIdx.x; pair < K2; pair += blockDim.x) {
    int k0 = pair * 2;
    uint32_t b = (uint32_t)base_r[k0 >> 6];
    uint16_t sm2 = *(const uint16_t*)(sm_r + k0);
    uint8_t ob = off_r[pair];
    uint32_t s0 = sm2 & 0xFFu, s1 = (sm2 >> 8) & 0xFFu;
    uint16_t w0 = (uint16_t)(((s0 & 0x80u) << 8) | ((b + (ob & 0x0Fu)) << 7) | (s0 & 0x7Fu));
    uint16_t w1 = (uint16_t)(((s1 & 0x80u) << 8) | ((b + (ob >> 4)) << 7) | (s1 & 0x7Fu));
    *(uint32_t*)(dst + k0) = (uint32_t)w0 | ((uint32_t)w1 << 16);
  }
  if (esc_ptr != nullptr) {
    __syncthreads();
    const int i0 = esc_ptr[row], i1 = esc_ptr[row + 1];
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
      dst[esc_k[i]] = esc_val[i];
    }
  }
}

__global__ void rows_df11_unpack_k(
    const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE,
    const int* __restrict__ esc_ptr, const int16_t* __restrict__ esc_k, const __nv_bfloat16* __restrict__ esc_val,
    __nv_bfloat16* __restrict__ out, int64_t N, int K) {
  const int64_t row = blockIdx.x;
  const int K2 = K >> 1, G64 = K >> 6;
  const uint8_t* sm_r = SM + (size_t)row * K;
  const uint8_t* off_r = OFF + (size_t)row * K2;
  const uint8_t* base_r = BASE + (size_t)row * G64;
  __nv_bfloat16* dst = out + (size_t)row * K;
  for (int pair = threadIdx.x; pair < K2; pair += blockDim.x) {
    int k0 = pair * 2;
    uint32_t b = (uint32_t)base_r[k0 >> 6];
    uint16_t sm2 = *(const uint16_t*)(sm_r + k0);
    uint8_t ob = off_r[pair];
    uint32_t s0 = sm2 & 0xFFu, s1 = (sm2 >> 8) & 0xFFu;
    uint16_t w0 = (uint16_t)(((s0 & 0x80u) << 8) | ((b + (ob & 0x0Fu)) << 7) | (s0 & 0x7Fu));
    uint16_t w1 = (uint16_t)(((s1 & 0x80u) << 8) | ((b + (ob >> 4)) << 7) | (s1 & 0x7Fu));
    *(uint32_t*)(dst + k0) = (uint32_t)w0 | ((uint32_t)w1 << 16);
  }
  if (esc_ptr != nullptr) {
    __syncthreads();
    const int i0 = esc_ptr[row], i1 = esc_ptr[row + 1];
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
      dst[esc_k[i]] = esc_val[i];
    }
  }
}

torch::Tensor embed_df11_gather(torch::Tensor ids, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE,
                                torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, int64_t K) {
  auto flat = ids.reshape({-1}).contiguous();
  int M = (int)flat.size(0);
  int64_t N = SM.size(0);
  auto out_shape = ids.sizes().vec();
  out_shape.push_back(K);
  auto out = torch::empty(out_shape, esc_val.options().dtype(torch::kBFloat16));
  if (M == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  const int* ep = esc_ptr.numel() > 0 ? esc_ptr.data_ptr<int>() : nullptr;
  const int16_t* ek = esc_k.numel() > 0 ? (const int16_t*)esc_k.data_ptr() : nullptr;
  const __nv_bfloat16* ev = esc_val.numel() > 0 ? (const __nv_bfloat16*)esc_val.data_ptr() : nullptr;
  if (flat.scalar_type() == torch::kInt32) {
    embed_df11_gather_k<int32_t><<<M, 256, 0, stream>>>(
        flat.data_ptr<int32_t>(), SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(), BASE.data_ptr<uint8_t>(),
        ep, ek, ev, (__nv_bfloat16*)out.data_ptr(), N, (int)K);
  } else {
    auto flat64 = flat.to(torch::kInt64);
    embed_df11_gather_k<int64_t><<<M, 256, 0, stream>>>(
        flat64.data_ptr<int64_t>(), SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(), BASE.data_ptr<uint8_t>(),
        ep, ek, ev, (__nv_bfloat16*)out.data_ptr(), N, (int)K);
  }
  return out;
}

void rows_df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W,
                      torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, int64_t K) {
  int64_t N = SM.size(0);
  if (N == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  rows_df11_unpack_k<<<(unsigned)N, 256, 0, stream>>>(
      SM.data_ptr<uint8_t>(), OFF.data_ptr<uint8_t>(), BASE.data_ptr<uint8_t>(),
      esc_ptr.numel() > 0 ? esc_ptr.data_ptr<int>() : nullptr,
      esc_k.numel() > 0 ? (const int16_t*)esc_k.data_ptr() : nullptr,
      esc_val.numel() > 0 ? (const __nv_bfloat16*)esc_val.data_ptr() : nullptr,
      (__nv_bfloat16*)W.data_ptr(), N, (int)K);
}
