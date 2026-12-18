"""eka_df11_analysis.py -- can EKA-1's BF16 weights be stored losslessly in fewer bits (DFloat11-style), and can a
matmul decode them for free at batch 100?

A. EXPONENT ANALYSIS (every tensor of the checkpoint, on the GPU)
   bf16 = sign(1) | exponent(8) | mantissa(7). Per weight group (layer / expert index folded out of the name):
   * H(exp): exponent entropy with one table per group; Huffman average code length (= what DFloat11 stores)
   * H(exp | tensor) and H(exp | row): entropy if every tensor / every output row gets its own table
   * H(sign+mantissa) (expected ~8 bits: incompressible) and H(full 16-bit symbol) (bound for any per-symbol code)
   * block scheme for a GPU decoder: per block of B consecutive weights along K one 8-bit base exponent; each weight
     stores sign+mantissa (8 bits) + a k-bit exponent offset. Exponents outside the block's window are "escapes".
       - top-anchored window [max-2^k+1, max] (cheap encoder, large weights always exact) and best window
       - (i)  escape-list cost:   8 + k + 8/B + 32 * escape_rate            (escape = 16-bit position + 16-bit value)
       - (ii) block fallback:     fit*(8+k) + (1-fit)*16 + 9/B             (blocks that do not fit stay raw BF16)
B. DECODE-IN-MATMUL BENCHMARK (real expert weights of one MoE layer, all 128 experts, 16 activation rows each)
   Triton grouped matmul C[e] = A[e] @ W[e]^T for the w13 shape (N=3712, K=1344) and the w2 shape (N=1344, K=1856):
     bf16   : weights read as BF16 (16 bits)
     packed : sign+mantissa plane (8 bits) + 4-bit offset plane + 1 base byte per 64 weights, decoded in registers
              right before tl.dot  (12.1 bits; escapes clamped in the benchmark only -- the timing question)
     cublas : torch.bmm on BF16
   prints time and effective weight bandwidth; checks the packed kernel against bf16 on the decoded weights.
Run from this folder:   modal run eka_df11_analysis.py::main     (~15 min of one H100)
"""
import modal

VOL = modal.Volume.from_name("eka1", create_if_missing=True)
image = (modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
         .pip_install("torch==2.9.0", "safetensors", "numpy", extra_index_url="https://download.pytorch.org/whl/cu129"))
app = modal.App("eka1-df11-analysis")

KS = (3, 4, 5)
BS = (32, 64, 128, 256)


def huffman_len(hist):
    import heapq
    items = [(int(c), i) for i, c in enumerate(hist) if c > 0]
    if len(items) == 1:
        return 1.0
    total = sum(c for c, _ in items)
    depth = {i: 0 for _, i in items}
    heap = [(c, n, [i]) for n, (c, i) in enumerate(items)]
    heapq.heapify(heap)
    n = len(heap)
    while len(heap) > 1:
        c1, _, s1 = heapq.heappop(heap)
        c2, _, s2 = heapq.heappop(heap)
        for i in s1 + s2:
            depth[i] += 1
        n += 1
        heapq.heappush(heap, (c1 + c2, n, s1 + s2))
    return sum(int(hist[i]) * depth[i] for i in depth) / total


def H(hist):
    import torch
    h = hist.double()
    p = h[h > 0] / h.sum()
    return float(-(p * p.log2()).sum())


def group_of(name):
    import re
    n = re.sub(r"\.\d+\.", ".#.", name)
    n = re.sub(r"\.\d+\.", ".#.", n)
    return n


class Acc:
    def __init__(self):
        import torch
        self.n = 0
        self.he = torch.zeros(256, dtype=torch.int64, device="cuda")
        self.hsm = torch.zeros(256, dtype=torch.int64, device="cuda")
        self.h16 = torch.zeros(65536, dtype=torch.int64, device="cuda")
        self.ht_bits = 0.0          # sum over tensors of numel * H(exp | tensor)
        self.hr_bits = 0.0          # sum over rows of n_row * H(exp | row)
        self.tensors = 0
        self.esc_top = {}           # (B,k) -> escapes
        self.esc_best = {}
        self.fit_top = {}           # (B,k) -> blocks that fit (window 2^k, no escape code)
        self.blocks = {}
        self.dtypes = set()


def ent_rows(counts):
    import torch
    c = counts.double()
    tot = c.sum(1, keepdim=True)
    p = c / tot.clamp(min=1)
    lg = torch.where(c > 0, p.log2(), torch.zeros_like(p))
    return float((-(p * lg).sum(1) * tot.squeeze(1)).sum())


def analyze_tensor(t, a):
    import torch
    a.dtypes.add(str(t.dtype))
    if t.dtype != torch.bfloat16:
        return
    t = t.contiguous()
    K = t.shape[-1] if t.dim() >= 2 else t.numel()
    u = t.view(torch.int16).to(torch.int32) & 0xFFFF
    u = u.reshape(-1)
    e = (u >> 7) & 0xFF
    sm = ((u >> 8) & 0x80) | (u & 0x7F)
    n = u.numel()
    a.n += n
    a.tensors += 1
    he = torch.bincount(e, minlength=256)
    a.he += he
    a.hsm += torch.bincount(sm, minlength=256)
    a.h16 += torch.bincount(u, minlength=65536)
    a.ht_bits += H(he) * n
    rows = n // K
    if rows > 1:
        CH = max(1, (1 << 26) // (K * 1))
        for r0 in range(0, rows, CH):
            r1 = min(rows, r0 + CH)
            er = e[r0 * K:r1 * K].reshape(r1 - r0, K)
            idx = (torch.arange(r1 - r0, device="cuda")[:, None] * 256 + er).reshape(-1)
            cnt = torch.bincount(idx, minlength=(r1 - r0) * 256).reshape(r1 - r0, 256)
            a.hr_bits += ent_rows(cnt)
    else:
        a.hr_bits += H(he) * n
    for B in BS:
        nb = n // B
        if nb == 0:
            continue
        eb = e[: nb * B].reshape(nb, B)
        CH = 1 << 20
        for b0 in range(0, nb, CH):
            b1 = min(nb, b0 + CH)
            x = eb[b0:b1]
            mx = x.amax(1)
            idx = (torch.arange(b1 - b0, device="cuda")[:, None] * 256 + x).reshape(-1)
            cnt = torch.bincount(idx, minlength=(b1 - b0) * 256).reshape(b1 - b0, 256)
            cs = torch.cat([torch.zeros(b1 - b0, 1, dtype=cnt.dtype, device="cuda"), cnt.cumsum(1)], 1)  # [nb,257]
            for k in KS:
                W = (1 << k) - 1                       # offsets 0..W-1, code W = escape
                lo = (mx - W + 1).clamp(min=0)
                cov_top = cs.gather(1, (mx + 1)[:, None]).squeeze(1) - cs.gather(1, lo[:, None]).squeeze(1)
                st = torch.arange(0, 257 - W, device="cuda")
                win = cs[:, st + W] - cs[:, st]       # [nb, 257-W] coverage of window starting at st
                cov_best = win.amax(1)
                key = (B, k)
                a.esc_top[key] = a.esc_top.get(key, 0) + int((B - cov_top).sum())
                a.esc_best[key] = a.esc_best.get(key, 0) + int((B - cov_best).sum())
                W2 = 1 << k                            # block-fallback variant: full 2^k window, no escape code
                lo2 = (mx - W2 + 1).clamp(min=0)
                cov2 = cs.gather(1, (mx + 1)[:, None]).squeeze(1) - cs.gather(1, lo2[:, None]).squeeze(1)
                a.fit_top[key] = a.fit_top.get(key, 0) + int((cov2 == B).sum())
                a.blocks[key] = a.blocks.get(key, 0) + (b1 - b0)


def report(name, a, out):
    if a.n == 0:
        return
    he = a.he.cpu()
    row = dict(group=name, numel=a.n, tensors=a.tensors, H_exp=H(he), huff=huffman_len(he.tolist()),
               H_exp_tensor=a.ht_bits / a.n, H_exp_row=a.hr_bits / a.n, H_sm=H(a.hsm.cpu()), H_16=H(a.h16.cpu()),
               used_exps=int((he > 0).sum()), top8=float(he.sort(descending=True).values[:8].sum() / he.sum()),
               top16=float(he.sort(descending=True).values[:16].sum() / he.sum()))
    sch = {}
    for (B, k), esc in a.esc_top.items():
        er_t = esc / (a.blocks[(B, k)] * B)
        er_b = a.esc_best[(B, k)] / (a.blocks[(B, k)] * B)
        fit = a.fit_top[(B, k)] / a.blocks[(B, k)]
        sch["B%d_k%d" % (B, k)] = dict(esc_top=er_t, esc_best=er_b, bits_esc_top=8 + k + 8 / B + 32 * er_t,
                                       bits_esc_best=8 + k + 8 / B + 32 * er_b, fit_top=fit,
                                       bits_fallback=fit * (8 + k) + (1 - fit) * 16 + 9 / B)
    row["schemes"] = sch
    out.append(row)
    print("\n== %s | %d tensors, %.3f G weights | exps used %d, top-8 cover %.4f, top-16 %.5f" % (
        name, a.tensors, a.n / 1e9, row["used_exps"], row["top8"], row["top16"]), flush=True)
    print("   H(exp) %.3f | Huffman %.3f -> %.2f bits/weight (DFloat11) | H(exp|tensor) %.3f | H(exp|row) %.3f | "
          "H(sign+mant) %.3f | H(16-bit) %.3f" % (row["H_exp"], row["huff"], 8 + row["huff"], row["H_exp_tensor"],
                                                  row["H_exp_row"], row["H_sm"], row["H_16"]), flush=True)
    print("   block scheme      esc%top   esc%best  bits(esc,top) bits(esc,best) fit(2^k win) bits(fallback)")
    for key in sorted(sch, key=lambda s: (int(s.split("_")[0][1:]), int(s.split("_k")[1]))):
        s = sch[key]
        print("   %-12s %9.4f %10.4f %13.3f %14.3f %12.4f %14.3f" % (
            key, 100 * s["esc_top"], 100 * s["esc_best"], s["bits_esc_top"], s["bits_esc_best"], s["fit_top"],
            s["bits_fallback"]), flush=True)


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3 * 3600, memory=131072)
def run():
    import glob
    import json
    import re
    import time
    import torch
    from safetensors import safe_open
    VOL.reload()
    files = sorted(glob.glob("/vol/repo/*.safetensors"))
    print("%d safetensors files" % len(files), flush=True)
    groups = {}
    names = []
    t0 = time.time()
    for f in files:
        with safe_open(f, framework="pt", device="cuda") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                names.append((k, tuple(t.shape), str(t.dtype)))
                g = group_of(k)
                analyze_tensor(t, groups.setdefault(g, Acc()))
                del t
        print("  %s done (%.0f s)" % (f.split("/")[-1], time.time() - t0), flush=True)
    print("\nsample tensor names:", flush=True)
    for k, s, d in names[:12] + [x for x in names if "expert" in x[0]][:8]:
        print("  ", k, s, d)
    out = []
    order = sorted(groups.items(), key=lambda x: -x[1].n)
    tot = Acc()
    for g, a in order:
        report(g, a, out)
    # whole model and the routed-expert subset
    for label, sel in (("ALL ROUTED EXPERTS", lambda g: "expert" in g and "shared" not in g),
                       ("ALL NON-EXPERT BF16", lambda g: not ("expert" in g and "shared" not in g)),
                       ("WHOLE MODEL", lambda g: True)):
        m = Acc()
        for g, a in groups.items():
            if not sel(g) or a.n == 0:
                continue
            m.n += a.n
            m.tensors += a.tensors
            m.he += a.he
            m.hsm += a.hsm
            m.h16 += a.h16
            m.ht_bits += a.ht_bits
            m.hr_bits += a.hr_bits
            for d_, s_ in ((m.esc_top, a.esc_top), (m.esc_best, a.esc_best), (m.fit_top, a.fit_top),
                           (m.blocks, a.blocks)):
                for kk, v in s_.items():
                    d_[kk] = d_.get(kk, 0) + v
        report(label, m, out)
    json.dump(out, open("/vol/out/df11_analysis.json", "w"), indent=1)
    VOL.commit()
    bench(names, files)


def bench(names, files):
    import re
    import torch
    import triton
    import triton.language as tl
    from safetensors import safe_open

    @triton.jit
    def mm_bf16(A, W, C, N, K, sAe, sAm, sWe, sWn, sCe, sCm,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pn = tl.program_id(0)
        e = tl.program_id(1)
        rm = tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        nm = rn < N
        acc = tl.zeros((BM, BN), tl.float32)
        for k0 in range(0, K, BK):
            a = tl.load(A + e * sAe + rm[:, None] * sAm + (k0 + rk)[None, :])
            w = tl.load(W + e * sWe + rn[:, None] * sWn + (k0 + rk)[None, :], mask=nm[:, None], other=0.0)
            acc += tl.dot(a, tl.trans(w))
        tl.store(C + e * sCe + rm[:, None] * sCm + rn[None, :], acc.to(tl.bfloat16), mask=nm[None, :])

    @triton.jit
    def mm_packed(A, SM, OFF, BASE, C, N, K, sAe, sAm, sSe, sSn, sOe, sOn, sBe, sBn, sCe, sCm,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pn = tl.program_id(0)
        e = tl.program_id(1)
        rm = tl.arange(0, BM)
        rn = pn * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        rk2 = tl.arange(0, BK // 2)
        nm = rn < N
        acc = tl.zeros((BM, BN), tl.float32)
        for kt in range(0, K // BK):
            k0 = kt * BK
            a = tl.load(A + e * sAe + rm[:, None] * sAm + (k0 + rk)[None, :])
            sm = tl.load(SM + e * sSe + rn[:, None] * sSn + (k0 + rk)[None, :], mask=nm[:, None], other=0).to(tl.int32)
            o = tl.load(OFF + e * sOe + rn[:, None] * sOn + (k0 // 2 + rk2)[None, :], mask=nm[:, None],
                        other=0).to(tl.int32)
            off = tl.reshape(tl.join(o & 15, o >> 4), (BN, BK))
            b = tl.load(BASE + e * sBe + rn * sBn + kt, mask=nm, other=0).to(tl.int32)
            bits = ((sm & 0x80) << 8) | ((b[:, None] + off) << 7) | (sm & 0x7F)
            w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
            acc += tl.dot(a, tl.trans(w))
        tl.store(C + e * sCe + rm[:, None] * sCm + rn[None, :], acc.to(tl.bfloat16), mask=nm[None, :])

    def encode(W):                                   # W [E,N,K] bf16 -> planes (top-anchored 16-wide window per 64)
        E, N, K = W.shape
        u = W.view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(E, N, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = eb - base[..., None]
        esc = float((d < 0).float().mean())
        off = d.clamp(0, 15).view(E, N, K)
        sm = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        o = (off[..., 0::2] | (off[..., 1::2] << 4)).to(torch.uint8)
        dec = ((((u >> 8) & 0x80) << 8) | ((base[..., None] + d.clamp(0, 15)).view(E, N, K) << 7) | (u & 0x7F))
        dec = dec.to(torch.int32).to(torch.int16).view(torch.bfloat16)   # what the packed kernel must reproduce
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

    # one middle MoE layer's routed experts from the checkpoint
    rx = re.compile(r"^model\.decoder\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)\.weight$")
    by = {}
    for k, s, d in names:
        m = rx.search(k)
        if m and "shared" not in k:
            by.setdefault(int(m.group(1)), {}).setdefault(m.group(3), {})[int(m.group(2))] = k
    if not by:
        print("no per-expert tensors found; names look like:", [n[0] for n in names if "expert" in n[0]][:5])
        return
    layers = sorted(by)
    L = layers[len(layers) // 2]
    projs = by[L]
    print("\n==== B. DECODE-IN-MATMUL BENCHMARK on layer %d experts, projections %s" % (L, sorted(projs)), flush=True)
    where = {}
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                where[k] = f

    def load(keys):
        ts = []
        for k in keys:
            with safe_open(where[k], framework="pt", device="cuda") as sf:
                ts.append(sf.get_tensor(k))
        return ts
    E = len(next(iter(projs.values())))
    up = [p for p in projs if "up" in p or "fc1" in p or "w1" in p or "w3" in p or "gate" in p]
    dn = [p for p in projs if p not in up]
    w13 = torch.stack([torch.cat(load([projs[p][i] for p in sorted(up)]), 0) for i in range(E)])
    w2 = torch.stack([torch.cat(load([projs[p][i] for p in sorted(dn)]), 0) for i in range(E)]) if dn else None
    for label, W in (("w13 (gate+up)", w13), ("w2 (down)", w2)):
        if W is None:
            continue
        W = W.contiguous()
        E, N, K = W.shape
        sm, o, base, dec, esc = encode(W)
        A = (torch.randn(E, 16, K, device="cuda") * 0.05).to(torch.bfloat16)
        C1 = torch.empty(E, 16, N, device="cuda", dtype=torch.bfloat16)
        C2 = torch.empty_like(C1)
        wbytes = W.numel() * 2
        pbytes = sm.numel() + o.numel() + base.numel()
        print("\n  %s: E=%d N=%d K=%d | bf16 %.3f GB, packed %.3f GB (%.2f bits/w) | top-anchored escapes %.4f%%"
              % (label, E, N, K, wbytes / 1e9, pbytes / 1e9, 8 * pbytes / W.numel(), 100 * esc), flush=True)
        best = {}
        for BN in (32, 64, 128):
            for nw in (4, 8):
                for ns in (3, 4, 5, 6):
                    g = (triton.cdiv(N, BN), E)
                    try:
                        t1 = timeit(lambda: mm_bf16[g](A, dec, C1, N, K, A.stride(0), A.stride(1), dec.stride(0),
                                                       dec.stride(1), C1.stride(0), C1.stride(1), BM=16, BN=BN, BK=64,
                                                       num_warps=nw, num_stages=ns))
                        t2 = timeit(lambda: mm_packed[g](A, sm, o, base, C2, N, K, A.stride(0), A.stride(1),
                                                         sm.stride(0), sm.stride(1), o.stride(0), o.stride(1),
                                                         base.stride(0), base.stride(1), C2.stride(0), C2.stride(1),
                                                         BM=16, BN=BN, BK=64, num_warps=nw, num_stages=ns))
                    except Exception as ex:
                        print("    BN %d w %d s %d failed: %s" % (BN, nw, ns, str(ex)[:200]), flush=True)
                        continue
                    print("    BN %3d warps %d stages %d | bf16 %.3f ms (%.0f GB/s) | packed %.3f ms (%.0f GB/s of "
                          "packed, %.0f GB/s bf16-equivalent)" % (BN, nw, ns, t1, wbytes / t1 / 1e6, t2,
                                                                  pbytes / t2 / 1e6, wbytes / t2 / 1e6), flush=True)
                    if "bf16" not in best or t1 < best["bf16"][0]:
                        best["bf16"] = (t1, BN, nw, ns)
                    if "packed" not in best or t2 < best["packed"][0]:
                        best["packed"] = (t2, BN, nw, ns)
        tb = timeit(lambda: torch.bmm(A, dec.transpose(1, 2)))
        (t1, *c1), (t2, *c2) = best["bf16"], best["packed"]
        for BN_, nw_, ns_ in [c1]:
            mm_bf16[(triton.cdiv(N, BN_), E)](A, dec, C1, N, K, A.stride(0), A.stride(1), dec.stride(0),
                                              dec.stride(1), C1.stride(0), C1.stride(1), BM=16, BN=BN_, BK=64,
                                              num_warps=nw_, num_stages=ns_)
        for BN_, nw_, ns_ in [c2]:
            mm_packed[(triton.cdiv(N, BN_), E)](A, sm, o, base, C2, N, K, A.stride(0), A.stride(1), sm.stride(0),
                                                sm.stride(1), o.stride(0), o.stride(1), base.stride(0),
                                                base.stride(1), C2.stride(0), C2.stride(1), BM=16, BN=BN_, BK=64,
                                                num_warps=nw_, num_stages=ns_)
        torch.cuda.synchronize()
        same = torch.equal(C1, C2)
        diff = float((C1.float() - C2.float()).abs().max())
        print("  BEST %s: bf16 %.3f ms %s | packed %.3f ms %s | cuBLAS bmm %.3f ms (%.0f GB/s) | packed/bf16 = %.3f "
              "(byte ratio %.3f) | outputs identical: %s (max diff %.2e)" % (
                  label, t1, c1, t2, c2, tb, wbytes / tb / 1e6, t2 / t1, pbytes / wbytes, same, diff), flush=True)


@app.local_entrypoint()
def main():
    run.remote()


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=3600, memory=131072)
def bench_remote():
    import glob
    from safetensors import safe_open
    VOL.reload()
    files = sorted(glob.glob("/vol/repo/*.safetensors"))
    names = []
    for f in files:
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                names.append((k, None, None))
    bench(names, files)


@app.local_entrypoint()
def bench_only():
    bench_remote.remote()
