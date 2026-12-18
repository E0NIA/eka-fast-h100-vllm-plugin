"""eka_df11_bench2.py -- v2 of the decode-in-matmul test (v1 in eka_df11_analysis.py: packed 1.29x SLOWER than bf16).

Changes vs v1:
  * nibble layout split by half-tile: byte j of K-tile t holds offset(k=64t+j) | offset(k=64t+32+j) << 4,
    so no interleave/reshape (v1's tl.join + reshape forces a register shuffle)
  * swap A/B: acc[N,M] += W_tile[N,K] @ A^T[K,M] -- the decoded weights are the left operand, which Hopper wgmma can
    take straight from registers (no shared-memory round trip for the decoded tile); M = 16 activation rows
  * correctness: packed vs bf16 on the decoded weights with the SAME kernel shape -> must be bit-identical
Kernels compared on all 128 experts of one MoE layer (real weights), w13 (N=3712,K=1344) and w2 (N=1344,K=1856):
  bf16_ab  : v1 orientation, bf16 weights          bf16_swap : swapped, bf16 weights
  pk_swap  : swapped, packed 12.1 bits             torch.bmm (cuBLAS)
Run from this folder:   modal run eka_df11_bench2.py::main      (~8 min of one H100)
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", extra_index_url="https://download.pytorch.org/whl/cu129"))
app = modal.App("eka1-df11-bench2")


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def run():
    import glob
    import re
    import torch
    import triton
    import triton.language as tl
    from safetensors import safe_open
    VOL.reload()

    @triton.jit
    def mm_bf16_swap(A, W, C, N, K, sAe, sAm, sWe, sWn, sCe, sCm,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pn = tl.program_id(0)
        e = tl.program_id(1)
        rm = tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        nm = rn < N
        acc = tl.zeros((BN, BM), tl.float32)
        for k0 in range(0, K, BK):
            w = tl.load(W + e * sWe + rn[:, None] * sWn + (k0 + rk)[None, :], mask=nm[:, None], other=0.0)
            a = tl.load(A + e * sAe + rm[None, :] * sAm + (k0 + rk)[:, None])          # [BK, BM]
            acc += tl.dot(w, a)
        tl.store(C + e * sCe + rm[None, :] * sCm + rn[:, None], acc.to(tl.bfloat16), mask=nm[:, None])

    @triton.jit
    def mm_pk_swap(A, SM, OFF, BASE, C, N, K, sAe, sAm, sSe, sSn, sOe, sOn, sBe, sBn, sCe, sCm,
                   BM: tl.constexpr, BN: tl.constexpr):
        pn = tl.program_id(0)
        e = tl.program_id(1)
        rm = tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rh = tl.arange(0, 32)
        nm = rn < N
        acc = tl.zeros((BN, BM), tl.float32)
        for kt in range(0, K // 64):
            k0 = kt * 64
            s0 = tl.load(SM + e * sSe + rn[:, None] * sSn + (k0 + rh)[None, :], mask=nm[:, None], other=0).to(tl.int32)
            s1 = tl.load(SM + e * sSe + rn[:, None] * sSn + (k0 + 32 + rh)[None, :], mask=nm[:, None],
                         other=0).to(tl.int32)
            o = tl.load(OFF + e * sOe + rn[:, None] * sOn + (kt * 32 + rh)[None, :], mask=nm[:, None],
                        other=0).to(tl.int32)
            b = tl.load(BASE + e * sBe + rn * sBn + kt, mask=nm, other=0).to(tl.int32)
            w0 = (((s0 & 0x80) << 8) | ((b[:, None] + (o & 15)) << 7) | (s0 & 0x7F)).to(tl.uint16).to(
                tl.bfloat16, bitcast=True)
            w1 = (((s1 & 0x80) << 8) | ((b[:, None] + (o >> 4)) << 7) | (s1 & 0x7F)).to(tl.uint16).to(
                tl.bfloat16, bitcast=True)
            a0 = tl.load(A + e * sAe + rm[None, :] * sAm + (k0 + rh)[:, None])
            a1 = tl.load(A + e * sAe + rm[None, :] * sAm + (k0 + 32 + rh)[:, None])
            acc += tl.dot(w0, a0)
            acc += tl.dot(w1, a1)
        tl.store(C + e * sCe + rm[None, :] * sCm + rn[:, None], acc.to(tl.bfloat16), mask=nm[:, None])

    def encode(W):
        E, N, K = W.shape
        u = W.view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(E, N, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = (eb - base[..., None])
        esc = float((d < 0).float().mean())
        d = d.clamp(0, 15)                                       # escapes clamped (timing test only)
        o = (d[..., :32] | (d[..., 32:] << 4)).to(torch.uint8).reshape(E, N, K // 2)
        sm = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        dec = ((((u >> 8) & 0x80) << 8) | ((base[..., None] + d).view(E, N, K) << 7) | (u & 0x7F))
        dec = dec.to(torch.int32).to(torch.int16).view(torch.bfloat16).contiguous()
        return sm.contiguous(), o.contiguous(), base.to(torch.uint8).contiguous(), dec, esc

    def timeit(f, it=30):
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
    print(torch.cuda.get_device_name(), flush=True)
    for label, W in (("w13", w13), ("w2", w2)):
        E, N, K = W.shape
        sm, o, base, dec, esc = encode(W)
        A = (torch.randn(E, 16, K, device="cuda") * 0.05).to(torch.bfloat16)
        wb = W.numel() * 2
        pb = sm.numel() + o.numel() + base.numel()
        print("\n== %s E=%d N=%d K=%d | bf16 %.3f GB | packed %.3f GB (%.2f bits) | escapes %.4f%%" % (
            label, E, N, K, wb / 1e9, pb / 1e9, 8 * pb / W.numel(), 100 * esc), flush=True)
        tb = timeit(lambda: torch.bmm(A, dec.transpose(1, 2)))
        print("  cuBLAS bmm %.3f ms (%.0f GB/s)" % (tb, wb / tb / 1e6), flush=True)
        best = {}
        for BN in (64, 128, 256):
            for nw in (4, 8):
                for ns in (2, 3, 4, 5):
                    g = (triton.cdiv(N, BN), E)
                    C1 = torch.empty(E, 16, N, device="cuda", dtype=torch.bfloat16)
                    C2 = torch.empty_like(C1)
                    try:
                        t1 = timeit(lambda: mm_bf16_swap[g](A, dec, C1, N, K, A.stride(0), A.stride(1), dec.stride(0),
                                                            dec.stride(1), C1.stride(0), C1.stride(1), BM=16, BN=BN,
                                                            BK=64, num_warps=nw, num_stages=ns))
                        t2 = timeit(lambda: mm_pk_swap[g](A, sm, o, base, C2, N, K, A.stride(0), A.stride(1),
                                                          sm.stride(0), sm.stride(1), o.stride(0), o.stride(1),
                                                          base.stride(0), base.stride(1), C2.stride(0), C2.stride(1),
                                                          BM=16, BN=BN, num_warps=nw, num_stages=ns))
                    except Exception as ex:
                        print("  BN %d w%d s%d failed: %s" % (BN, nw, ns, str(ex)[:160]), flush=True)
                        continue
                    torch.cuda.synchronize()
                    d = float((C1.float() - C2.float()).abs().max())
                    print("  BN %3d w%d s%d | bf16_swap %.3f ms (%4.0f GB/s) | pk_swap %.3f ms (%4.0f GB/s packed, "
                          "%4.0f bf16-eq) | ratio %.3f | maxdiff %.1e" % (BN, nw, ns, t1, wb / t1 / 1e6, t2,
                                                                         pb / t2 / 1e6, wb / t2 / 1e6, t2 / t1, d),
                          flush=True)
                    for key, t in (("bf16_swap", t1), ("pk_swap", t2)):
                        if key not in best or t < best[key][0]:
                            best[key] = (t, BN, nw, ns)
        print("  BEST %s: cuBLAS %.3f | bf16_swap %.3f %s | pk_swap %.3f %s | pk/best-bf16 = %.3f (bytes %.3f)" % (
            label, tb, best["bf16_swap"][0], best["bf16_swap"][1:], best["pk_swap"][0], best["pk_swap"][1:],
            best["pk_swap"][0] / min(tb, best["bf16_swap"][0]), pb / wb), flush=True)


@app.local_entrypoint()
def main():
    run.remote()
