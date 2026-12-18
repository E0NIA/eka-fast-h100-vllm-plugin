"""eka_df11_cuda.py -- DF11-style lossless 12.1-bit expert weights, v3: hand-written CUDA decode-in-matmul.

Triton v1/v2 (eka_df11_analysis.py / eka_df11_bench2.py) decoded one weight per 32-bit op and were 11-32% SLOWER than
BF16. Here:
  * weights are pre-permuted offline into the exact mma.sync m16n8k16 B-fragment order: per 64-wide K tile and group of
    8 output rows, lane (4r+q) does ONE 16-byte load of its sign|mantissa bytes and ONE 8-byte load of its offset
    nibbles -- coalesced 512 B / 256 B per warp, no shuffles
  * decode two weights per 32-bit op: prmt spreads 2 bytes into 2 16-bit lanes, masks move sign to bit 15, nibble pair
    -> (offset + base) << 7 added per 16-bit lane; result register = 2 bf16 = one mma B register
  * activations (16 rows) staged once per block in shared memory (ldmatrix); next tile's packed data prefetched into
    registers while the current tile is decoded + multiplied
  * an identical kernel reading BF16 weights in the same permuted layout is the like-for-like baseline (plus cuBLAS bmm)
Packed and BF16 kernels must give bit-identical outputs (same mma order, lossless decode).
Run from this folder:   modal run eka_df11_cuda.py::main      (~10 min of one H100)
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", "ninja",
                      extra_index_url="https://download.pytorch.org/whl/cu129")
         .env({"CUDA_HOME": "/usr/local/cuda", "TORCH_CUDA_ARCH_LIST": "9.0"}))
app = modal.App("eka1-df11-cuda")

CUDA_SRC = r'''
#include <torch/extension.h>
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

// decode pair j (weights 2j, 2j+1 of this lane's 16) -> one bf16x2 register
__device__ __forceinline__ uint32_t dec_pair(uint32_t smw, int hi, uint32_t ob, uint32_t B2) {
  uint32_t P = prmt(smw, 0u, hi ? 0x4342u : 0x4140u);           // [0 | s1 | 0 | s0] as 16-bit lanes
  uint32_t M = (P & 0x007F007Fu) | ((P << 8) & 0x80008000u);   // mantissa + sign per lane
  uint32_t O = (ob & 0x0Fu) | ((ob & 0xF0u) << 12);            // offsets per lane
  return M | ((O + B2) << 7);
}

struct Tile { uint4 s0, s1; uint2 o0, o1; uint32_t b0, b1; };

template <bool PACKED, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
moe_mm(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF,
       const uint8_t* __restrict__ BASE, const __nv_bfloat16* __restrict__ WB, __nv_bfloat16* __restrict__ C,
       int N, int K) {
  extern __shared__ __align__(16) __nv_bfloat16 As[];
  const int KS = K + 8;
  const int e = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const __nv_bfloat16* Ae = A + (size_t)e * 16 * K;
  for (int i = threadIdx.x; i < 2 * K; i += blockDim.x) {          // 16 rows x K/8 uint4
    int r = i / (K / 8), c = (i % (K / 8)) * 8;
    *(uint4*)&As[r * KS + c] = *(const uint4*)&Ae[(size_t)r * K + c];
  }
  __syncthreads();
  const int G = N / 8, T = K / 64;
  const int g0 = (blockIdx.x * WARPS + warp) * 2;
  if (g0 >= G) return;
  const bool two = (g0 + 1) < G;
  const int r = lane >> 2, q = lane & 3;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  const size_t idx0 = ((size_t)e * G + g0) * T, idx1 = idx0 + T;

  if (PACKED) {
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
      uint32_t af[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) ldsm_x4(af[s], &As[(lane & 15) * KS + t * 64 + s * 16 + (lane >> 4) * 8]);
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
        for (int s = 0; s < 4; ++s) mma16816(acc[gi], af[s], b[2 * s], b[2 * s + 1]);
      }
      cur = nxt;
    }
  } else {
    auto load = [&](int t, uint4* v) {
      const uint4* p0 = (const uint4*)(WB + (idx0 + t) * 512 + lane * 16);
      v[0] = ldg16(p0); v[1] = ldg16(p0 + 1);
      if (two) { const uint4* p1 = (const uint4*)(WB + (idx1 + t) * 512 + lane * 16); v[2] = ldg16(p1); v[3] = ldg16(p1 + 1); }
      else { v[2] = make_uint4(0, 0, 0, 0); v[3] = v[2]; }
    };
    uint4 cur[4], nxt[4];
    load(0, cur);
    for (int t = 0; t < T; ++t) {
      if (t + 1 < T) load(t + 1, nxt);
      uint32_t af[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) ldsm_x4(af[s], &As[(lane & 15) * KS + t * 64 + s * 16 + (lane >> 4) * 8]);
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        if (gi == 1 && !two) break;
        uint4 v0 = cur[2 * gi], v1 = cur[2 * gi + 1];
        uint32_t b[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int s = 0; s < 4; ++s) mma16816(acc[gi], af[s], b[2 * s], b[2 * s + 1]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) cur[i] = nxt[i];
    }
  }
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    if (gi == 1 && !two) break;
    int n = (g0 + gi) * 8 + 2 * q;
    __nv_bfloat162 lo = __floats2bfloat162_rn(acc[gi][0], acc[gi][1]);
    __nv_bfloat162 hi = __floats2bfloat162_rn(acc[gi][2], acc[gi][3]);
    *(__nv_bfloat162*)&C[((size_t)e * 16 + r) * N + n] = lo;
    *(__nv_bfloat162*)&C[((size_t)e * 16 + r + 8) * N + n] = hi;
  }
}

template <bool PACKED, int WARPS>
void launch(torch::Tensor A, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor WB,
            torch::Tensor C, int N, int K) {
  int E = A.size(0), G = N / 8;
  int units = (G + 1) / 2;                       // one warp = 2 groups of 8 rows
  dim3 grid((units + WARPS - 1) / WARPS, E);
  size_t smem = (size_t)16 * (K + 8) * 2;
  auto kern = moe_mm<PACKED, WARPS>;
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  kern<<<grid, WARPS * 32, smem>>>(
      (const __nv_bfloat16*)A.data_ptr(), PACKED ? SM.data_ptr<uint8_t>() : nullptr,
      PACKED ? OFF.data_ptr<uint8_t>() : nullptr, PACKED ? BASE.data_ptr<uint8_t>() : nullptr,
      PACKED ? nullptr : (const __nv_bfloat16*)WB.data_ptr(), (__nv_bfloat16*)C.data_ptr(), N, K);
}

void run(torch::Tensor A, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor WB,
         torch::Tensor C, int64_t N, int64_t K, bool packed, int64_t warps) {
  if (packed) { if (warps == 4) launch<true, 4>(A, SM, OFF, BASE, WB, C, N, K); else launch<true, 8>(A, SM, OFF, BASE, WB, C, N, K); }
  else { if (warps == 4) launch<false, 4>(A, SM, OFF, BASE, WB, C, N, K); else launch<false, 8>(A, SM, OFF, BASE, WB, C, N, K); }
}
'''
CPP_SRC = ("void run(torch::Tensor A, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor WB, "
           "torch::Tensor C, int64_t N, int64_t K, bool packed, int64_t warps);")


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def run():
    import glob
    import re
    import torch
    from safetensors import safe_open
    from torch.utils.cpp_extension import load_inline
    VOL.reload()
    ext = load_inline("df11mm", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["run"],
                      extra_cuda_cflags=["-O3", "-arch=sm_90a", "--use_fast_math", "-lineinfo"], verbose=False)
    print("built", torch.cuda.get_device_name(), flush=True)

    perm = torch.tensor([[16 * s + 2 * q + d for s in range(4) for d in (0, 1, 8, 9)] for q in range(4)]).flatten()

    def to_frag(X):                       # X [E,N,K] (any dtype) -> [E, G, T, 8, 64] in fragment order
        E, N, K = X.shape
        G, T = N // 8, K // 64
        X = X.view(E, G, 8, T, 64)[..., perm.to(X.device)]
        return X.permute(0, 1, 3, 2, 4).contiguous()

    def encode(W):
        E, N, K = W.shape
        u = W.view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(E, N, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = eb - base[..., None]
        esc = float((d < 0).float().mean())
        d = d.clamp(0, 15).view(E, N, K)
        sm = (((u >> 8) & 0x80) | (u & 0x7F))
        dec = ((((u >> 8) & 0x80) << 8) | ((base.repeat_interleave(64, -1) + d) << 7) | (u & 0x7F))
        dec = dec.to(torch.int32).to(torch.int16).view(torch.bfloat16)
        smf = to_frag(sm).to(torch.uint8).contiguous()
        df = to_frag(d)                                        # [E,G,T,8,64] in lane order (q-major 16 each)
        of = (df[..., 0::2] | (df[..., 1::2] << 4)).to(torch.uint8).contiguous()   # pairs (2j, 2j+1)
        bf = base.view(E, N // 8, 8, K // 64).permute(0, 1, 3, 2).to(torch.uint8).contiguous()
        wbf = to_frag(dec.view(torch.int16)).view(torch.bfloat16).contiguous()
        return smf, of, bf, wbf, dec.contiguous(), esc

    def timeit(f, it=40):
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(it):
            f()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) / it

    files = sorted(glob.glob("/vol/repo/*.safetensors"))
    where = {}
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                where[k] = f
    L = 27
    rx = re.compile(r"^model\.decoder\.layers\.%d\.mlp\.experts\.(\d+)\.(.+)\.weight$" % L)
    projs = {}
    for k in where:
        m = rx.match(k)
        if m:
            projs.setdefault(m.group(2), {})[int(m.group(1))] = k

    def load(k):
        with safe_open(where[k], framework="pt", device="cuda") as sf:
            return sf.get_tensor(k)
    E = len(projs["linear_fc2"])
    w13 = torch.stack([torch.cat([load(projs["linear_fc1.gate_proj"][i]), load(projs["linear_fc1.up_proj"][i])], 0)
                       for i in range(E)]).contiguous()
    w2 = torch.stack([load(projs["linear_fc2"][i]) for i in range(E)]).contiguous()
    # bandwidth roofline on this card
    x = torch.empty(2 * 1024**3, dtype=torch.uint8, device="cuda")
    t = timeit(lambda: x.view(torch.int64).sum())
    print("read-only roofline (int64 sum of 2 GiB): %.0f GB/s" % (x.numel() / t / 1e6), flush=True)
    del x
    for label, W in (("w13", w13), ("w2", w2)):
        E, N, K = W.shape
        smf, of, bf, wbf, dec, esc = encode(W)
        A = (torch.randn(E, 16, K, device="cuda") * 0.05).to(torch.bfloat16)
        wb = W.numel() * 2
        pb = smf.numel() + of.numel() + bf.numel()
        print("\n== %s E=%d N=%d K=%d | bf16 %.3f GB | packed %.3f GB (%.2f bits, escapes %.4f%%)" % (
            label, E, N, K, wb / 1e9, pb / 1e9, 8 * pb / W.numel(), 100 * esc), flush=True)
        ref = torch.bmm(A, dec.transpose(1, 2))
        tb = timeit(lambda: torch.bmm(A, dec.transpose(1, 2)))
        print("  cuBLAS bmm          %.3f ms  %5.0f GB/s" % (tb, wb / tb / 1e6), flush=True)
        dummy = torch.empty(1, dtype=torch.uint8, device="cuda")
        for warps in (4, 8):
            Cb = torch.empty(E, 16, N, device="cuda", dtype=torch.bfloat16)
            Cp = torch.empty_like(Cb)
            ext.run(A, dummy, dummy, dummy, wbf, Cb, N, K, False, warps)
            ext.run(A, smf, of, bf, wbf, Cp, N, K, True, warps)
            torch.cuda.synchronize()
            t1 = timeit(lambda: ext.run(A, dummy, dummy, dummy, wbf, Cb, N, K, False, warps))
            t2 = timeit(lambda: ext.run(A, smf, of, bf, wbf, Cp, N, K, True, warps))
            same = torch.equal(Cb, Cp)
            err = float((Cb.float() - ref.float()).abs().max() / ref.float().abs().max())
            print("  warps %d | cuda bf16 %.3f ms %5.0f GB/s | cuda packed %.3f ms (%5.0f GB/s packed, %5.0f bf16-eq) "
                  "| packed/bf16 %.3f, packed/cuBLAS %.3f | packed==bf16 bit-exact: %s | vs cuBLAS rel err %.1e" % (
                      warps, t1, wb / t1 / 1e6, t2, pb / t2 / 1e6, wb / t2 / 1e6, t2 / t1, t2 / tb, same, err),
                  flush=True)


@app.local_entrypoint()
def main():
    run.remote()
