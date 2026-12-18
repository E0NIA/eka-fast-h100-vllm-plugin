"""DF11-style 12.1-bit expert weights for EKA-1's routed MoE (vLLM integration).

Format per expert matrix W [N, K] (bf16), 64-wide K tiles, groups of 8 output rows, pre-permuted into the mma.sync
m16n8k16 B-fragment order (lane 4r+q owns row r and k = 16s + 2q + {0,1,8,9}, s = 0..3):
  SM   uint8 [E, N/8, K/64, 8, 64]   sign | 7-bit mantissa
  OFF  uint8 [E, N/8, K/64, 8, 32]   two 4-bit exponent offsets per byte (fragment pairs)
  BASE uint8 [E, N/8, K/64, 8]       base exponent of the (row, tile)
exponent = base + offset, base = max exponent in the 64-weight run - 15. Weights below the window ("escapes",
~0.02% of EKA-1's expert weights, all < 2^-15 x the run's largest weight) decode to the window bottom and are fixed
exactly from a per-row list (CSR: ptr, k, true value, clamped value): the matmul kernels add a*(true - clamped) in FP32
before rounding, and the unpack path writes the true values, so the format is lossless.
The routed kernel: one block = one expert's BM (16 or 32) sorted (token, k) rows from moe_align_block_size; rows are
gathered into shared memory, multiplied against the expert's packed weights decoded in registers, and scattered to
C[sorted_id]. Launches on the current stream (CUDA-graph safe).
"""
import os

import torch

_CSRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "df11.cu")
_CSRC_DENSE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "csrc", "dense_wgmma.cu")
_CPP_DECL = ("void moe_df11_mm(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids, "
             "torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, "
             "torch::Tensor C, int64_t N, int64_t K, int64_t mt, int64_t warps, torch::Tensor esc_ptr, "
             "torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);\n"
             "void df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W, int64_t E, "
             "int64_t N, int64_t K, int64_t interleaved, torch::Tensor esc_ptr, torch::Tensor esc_k, "
             "torch::Tensor esc_val);\n"
             "void moe_df11_mm_act(torch::Tensor X, int64_t xdiv, torch::Tensor sorted_ids, torch::Tensor expert_ids, "
             "torch::Tensor ntpp, int64_t num_valid, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, "
             "torch::Tensor C, int64_t N, int64_t K, torch::Tensor topk_w, torch::Tensor esc_ptr, "
             "torch::Tensor esc_k, torch::Tensor esc_val, torch::Tensor esc_clamp);\n"
             "torch::Tensor embed_df11_gather(torch::Tensor ids, torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, "
             "torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, int64_t K);\n"
             "void rows_df11_unpack(torch::Tensor SM, torch::Tensor OFF, torch::Tensor BASE, torch::Tensor W, "
             "torch::Tensor esc_ptr, torch::Tensor esc_k, torch::Tensor esc_val, int64_t K);\n"
             "torch::Tensor make_tmap(torch::Tensor W, int64_t b_mn);\n"
             "torch::Tensor wgmma_tma_bf16_mm(torch::Tensor X, torch::Tensor W, torch::Tensor tB, torch::Tensor WS, "
             "int64_t N, int64_t K, int64_t nt, int64_t stages, int64_t split_k);")

_EXT = None


def ext():
    global _EXT
    if _EXT is None:
        try:                                   # built at pip-install time (setup.py)
            from eka_vllm_fast import _C as built
            _EXT = built
        except ImportError:                    # fall back to a JIT build of the shipped source
            from torch.utils.cpp_extension import load_inline
            cu = open(_CSRC, encoding="utf-8").read() + "\n" + open(_CSRC_DENSE, encoding="utf-8").read()
            _EXT = load_inline("eka_df11", cpp_sources=_CPP_DECL, cuda_sources=cu,
                               functions=["moe_df11_mm", "df11_unpack", "moe_df11_mm_act",
                                          "embed_df11_gather", "rows_df11_unpack", "make_tmap",
                                          "wgmma_tma_bf16_mm"],
                               extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                               verbose=False)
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
def encode(W: torch.Tensor, chunk: int = 4, interleave: bool = False):
    """W [E, N, K] bf16 -> (SM, OFF, BASE, esc) with esc = dict(ptr, k, val, clamp, n): the exact escape list
    (CSR over the E*N rows). Lossless: decode(SM, OFF, BASE) with escapes patched == W bit for bit.
    Processed `chunk` experts at a time to bound memory."""
    E, N, K = W.shape
    assert N % 8 == 0 and K % 64 == 0
    SM = torch.empty(E, N // 8, K // 64, 8, 64, dtype=torch.uint8, device=W.device)
    OFF = torch.empty(E, N // 8, K // 64, 8, 32, dtype=torch.uint8, device=W.device)
    BASE = torch.empty(E, N // 8, K // 64, 8, dtype=torch.uint8, device=W.device)
    counts, ks, vals, clamps = [], [], [], []
    for e0 in range(0, E, chunk):
        e1 = min(E, e0 + chunk)
        wc = W[e0:e1]
        if interleave:
            wc = wc.view(e1 - e0, 2, N // 2, K).transpose(1, 2).reshape(e1 - e0, N, K)
        else:
            wc = wc.contiguous()
        u = wc.view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(e1 - e0, N, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = eb - base[..., None]
        mask = (d < 0).view(e1 - e0, N, K)
        counts.append(mask.sum(-1).reshape(-1).to(torch.int32))
        d = d.clamp(0, 15).view(e1 - e0, N, K)
        sm = ((u >> 8) & 0x80) | (u & 0x7F)
        if bool(mask.any()):
            ee, nn, kk = mask.nonzero(as_tuple=True)              # row-major order = CSR order
            clamped = (((u >> 8) & 0x80) << 8) | ((base.repeat_interleave(64, -1) + d) << 7) | (u & 0x7F)
            ks.append(kk.to(torch.int16))
            vals.append(wc[ee, nn, kk].contiguous())
            clamps.append(clamped[ee, nn, kk].to(torch.int32).to(torch.int16).view(torch.bfloat16))
            del clamped
        del wc
        SM[e0:e1] = _to_frag(sm).to(torch.uint8)
        df = _to_frag(d)
        OFF[e0:e1] = (df[..., 0::2] | (df[..., 1::2] << 4)).to(torch.uint8)
        BASE[e0:e1] = base.view(e1 - e0, N // 8, 8, K // 64).permute(0, 1, 3, 2).to(torch.uint8)
        del u, ex, eb, base, d, sm, df, mask
    cnt = torch.cat(counts)
    ptr = torch.zeros(E * N + 1, dtype=torch.int32, device=W.device)
    ptr[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    n = int(ptr[-1])
    if n == 0:
        z = torch.empty(0, dtype=torch.int32, device=W.device)
        return SM, OFF, BASE, dict(ptr=z, k=z.to(torch.int16), val=z.to(torch.bfloat16), clamp=z.to(torch.bfloat16),
                                   n=0)
    return SM, OFF, BASE, dict(ptr=ptr, k=torch.cat(ks), val=torch.cat(vals), clamp=torch.cat(clamps), n=n)


@torch.no_grad()
def encode_rows(W: torch.Tensor, chunk: int = 8192):
    """Lossless row-wise DF11 encoding for large tables like embed_tokens [N, K] (K % 64 == 0).
    Returns (SM, OFF, BASE, esc) where esc has (ptr, k, val, n)."""
    N, K = W.shape
    assert K % 64 == 0
    SM = torch.empty(N, K, dtype=torch.uint8, device=W.device)
    OFF = torch.empty(N, K // 2, dtype=torch.uint8, device=W.device)
    BASE = torch.empty(N, K // 64, dtype=torch.uint8, device=W.device)
    counts, ks, vals = [], [], []
    for r0 in range(0, N, chunk):
        r1 = min(N, r0 + chunk)
        u = W[r0:r1].contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
        ex = (u >> 7) & 0xFF
        eb = ex.view(r1 - r0, K // 64, 64)
        base = (eb.amax(-1) - 15).clamp(min=0)
        d = eb - base[..., None]
        mask = (d < 0).view(r1 - r0, K)
        counts.append(mask.sum(-1).to(torch.int32))
        d = d.clamp(0, 15).view(r1 - r0, K)
        if bool(mask.any()):
            nn, kk = mask.nonzero(as_tuple=True)
            ks.append(kk.to(torch.int16))
            vals.append(W[r0:r1][nn, kk].contiguous())
        SM[r0:r1] = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        OFF[r0:r1] = ((d[:, 0::2] & 0xF) | ((d[:, 1::2] & 0xF) << 4)).to(torch.uint8)
        BASE[r0:r1] = base.to(torch.uint8)
        del u, ex, eb, base, d, mask
    cnt = torch.cat(counts)
    ptr = torch.zeros(N + 1, dtype=torch.int32, device=W.device)
    ptr[1:] = torch.cumsum(cnt, 0).to(torch.int32)
    n = int(ptr[-1])
    if n == 0:
        z = torch.empty(0, dtype=torch.int32, device=W.device)
        return SM, OFF, BASE, dict(ptr=z, k=z.to(torch.int16), val=z.to(torch.bfloat16), n=0)
    return SM, OFF, BASE, dict(ptr=ptr, k=torch.cat(ks), val=torch.cat(vals), n=n)
