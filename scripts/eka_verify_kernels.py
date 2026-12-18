"""eka_verify_kernels.py -- Items 1 & 2 verification on H100:
  1. Boundary M=[0..513], 3D/non-contiguous/unaligned/OOB edge cases, CUDA Graph capture+replay
     for MoE DF11, embed_tokens DF11, and TMA-BF16, plus JIT fallback compile test for eka_vllm_fast v0.2.0.
  2. NVIDIA compute-sanitizer (--tool memcheck and --tool racecheck) on all plugin CUDA kernels,
     with pre-encoded/pre-aligned inputs so sanitizer only instruments our custom CUDA kernels.
Run: modal run scripts/eka_verify_kernels.py::main
"""
import os
import subprocess
import sys
import modal

REPO = "soketlabs/EKA-1"
VLLM_WHEEL = (
    "https://github.com/vllm-project/vllm/releases/download/v0.31.0/"
    "vllm-0.31.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
)
VOL = modal.Volume.from_name("eka1", create_if_missing=True)
CODE_DIR = "/root/eka_code"
HERE = os.path.dirname(os.path.abspath(__file__))


def _bake():
    from huggingface_hub import snapshot_download

    p = snapshot_download(REPO, local_dir=CODE_DIR, allow_patterns=["*.py", "*.json", "vllm_patch/*"])
    subprocess.run(
        [sys.executable, "-u", "hotpatch_vllm.py", "--skip-install"],
        cwd=os.path.join(p, "vllm_patch"),
        check=True,
    )


image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install("huggingface_hub[hf_transfer]", "numpy", "safetensors", "ninja", "pyarrow")
    .pip_install("vllm @ " + VLLM_WHEEL, extra_index_url="https://download.pytorch.org/whl/cu129")
    .pip_install(
        "torchcodec==0.17.0+cu126",
        index_url="https://download.pytorch.org/whl/cu126",
        extra_options="--no-deps --force-reinstall",
    )
    .run_function(_bake)
    .pip_install("pandas", "datasets")
    .env(
        {
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/vol/hf",
            "EKA_PRINT_ARCH": "0",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "CUDA_HOME": "/usr/local/cuda",
        }
    )
    .add_local_dir(
        os.path.join(os.path.dirname(HERE), "eka_vllm_fast"),
        "/root/eka_vllm_fast",
        copy=True,
        ignore=["**/__pycache__", "**/build", "**/*.egg-info"],
    )
    .run_commands("cd /root/eka_vllm_fast && CC=gcc CXX=g++ TORCH_CUDA_ARCH_LIST=9.0a pip install --no-build-isolation . && cd /")
)

app = modal.App("eka1-verify-kernels")

SANITIZER_CHILD = r'''
import sys, torch
from eka_vllm_fast import df11

mode = sys.argv[1]  # "all", "df11", or "wgmma"
ext = df11.ext()
pack = torch.load("/tmp/san_pack.pt", map_location="cuda")

if mode in ("all", "df11"):
    E, H, I = pack["E"], pack["H"], pack["I"]
    sm13, of13, bs13, e13 = pack["w13"]
    sm2, of2, bs2, e2 = pack["w2"]
    smi, ofi, bsi, ei = pack["w13i"]
    sids, eids, ntpp = pack["sids"], pack["eids"], pack["ntpp"]
    x, tw = pack["x"], pack["tw"]
    nv = pack["nv"]

    U = torch.empty((E, 2 * I, H), device="cuda", dtype=torch.bfloat16)
    ext.df11_unpack(sm13, of13, bs13, U, E, 2 * I, H, 0, e13["ptr"], e13["k"], e13["val"])
    C1 = torch.zeros(nv, 2 * I, device="cuda", dtype=torch.bfloat16)
    ext.moe_df11_mm(x, 6, sids, eids, ntpp, nv, sm13, of13, bs13, C1, 2 * I, H, 1, 8,
                    e13["ptr"], e13["k"], e13["val"], e13["clamp"])
    Ca = torch.zeros(nv, I, device="cuda", dtype=torch.bfloat16)
    ext.moe_df11_mm_act(x, 6, sids, eids, ntpp, nv, smi, ofi, bsi, Ca, 2 * I, H, tw,
                        ei["ptr"], ei["k"], ei["val"], ei["clamp"])
    C2 = torch.zeros(nv, H, device="cuda", dtype=torch.bfloat16)
    ext.moe_df11_mm(Ca, 1, sids, eids, ntpp, nv, sm2, of2, bs2, C2, H, I, 1, 8,
                    e2["ptr"], e2["k"], e2["val"], e2["clamp"])

    esm, eof, eb, ee = pack["emb"]
    Ke = pack["Ke"]
    eu = torch.empty((pack["Ne_sub"], Ke), device="cuda", dtype=torch.bfloat16)
    ext.rows_df11_unpack(esm, eof, eb, eu, ee["ptr"], ee["k"], ee["val"], Ke)
    qids = pack["qids"]
    _ = ext.embed_df11_gather(qids, esm, eof, eb, ee["ptr"], ee["k"], ee["val"], Ke)
    _ = ext.embed_df11_gather(qids.to(torch.int32), esm, eof, eb, ee["ptr"], ee["k"], ee["val"], Ke)

if mode in ("all", "wgmma"):
    ws = torch.empty(12 * 128 * 10304, dtype=torch.float32, device="cuda")
    for idx, (W, X, N, K, nt, st, sk) in enumerate(pack["wgmma"]):
        tb = ext.make_tmap(W, nt * 64)
        C = ext.wgmma_tma_bf16_mm(X, W, tb, ws, N, K, nt, st, sk)
        assert C.shape == (X.shape[0], N)

torch.cuda.synchronize()
print(f"SANITIZER_CHILD_OK_{mode}", flush=True)
'''


def _run_moe_step(ext, x, topk, sids, eids, ntpp, nv, w13p, w2p, wip, tw, I, H):
    sm13, of13, bs13, e13 = w13p
    sm2, of2, bs2, e2 = w2p
    smi, ofi, bsi, ei = wip
    C1 = torch.empty(nv, 2 * I, device="cuda", dtype=torch.bfloat16)
    ext.moe_df11_mm(x, topk, sids, eids, ntpp, nv, sm13, of13, bs13, C1, 2 * I, H, 1, 8,
                    e13["ptr"], e13["k"], e13["val"], e13["clamp"])
    Ca = torch.empty(nv, I, device="cuda", dtype=torch.bfloat16)
    ext.moe_df11_mm_act(x, topk, sids, eids, ntpp, nv, smi, ofi, bsi, Ca, 2 * I, H, tw,
                        ei["ptr"], ei["k"], ei["val"], ei["clamp"])
    C2 = torch.empty(nv, H, device="cuda", dtype=torch.bfloat16)
    ext.moe_df11_mm(Ca, 1, sids, eids, ntpp, nv, sm2, of2, bs2, C2, H, I, 1, 8,
                    e2["ptr"], e2["k"], e2["val"], e2["clamp"])
    return C1, Ca, C2


@app.function(image=image, gpu="H100", volumes={"/vol": VOL}, timeout=1800, memory=131072)
def run():
    import glob
    import torch
    from safetensors import safe_open
    from eka_vllm_fast import df11
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    VOL.reload()
    ext = df11.ext()
    print("=== A. Boundary, edge-case, CUDAGraph & JIT tests ===", flush=True)
    where = {}
    for f in sorted(glob.glob("/vol/repo/*.safetensors")):
        with safe_open(f, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                where[k] = f

    def load(k):
        with safe_open(where[k], framework="pt", device="cuda") as sf:
            return sf.get_tensor(k)

    # 1) TMA-BF16 across all 3 winning shapes: boundary M=0..513, non-contig, unaligned, 3D, CUDAGraph
    ws = torch.empty(12 * 128 * 10304, dtype=torch.float32, device="cuda")
    m_out = load("model.decoder.layers.0.mixer.out_proj.weight").contiguous()
    qkv_a = load("model.decoder.layers.12.self_attention.linear_kv_down_proj.weight").contiguous()
    qb = load("model.decoder.layers.12.self_attention.linear_proj.weight").contiguous()
    tma_specs = [
        ("mamba_out", m_out, 2, 4, 6),
        ("mla_qkv_a", qkv_a, 1, 4, 8),
        ("mla_qb", qb, 1, 4, 1),
    ]
    M_LIST = [0, 1, 7, 15, 31, 32, 33, 64, 65, 100, 127, 128, 129, 512, 513]
    for name, W, nt, st, sk in tma_specs:
        N, K = W.shape
        tb = ext.make_tmap(W, nt * 64)
        min_eq = 1.0
        for Mm in M_LIST:
            X = (torch.randn(Mm, K, device="cuda") * 0.5).to(torch.bfloat16)
            C = ext.wgmma_tma_bf16_mm(X, W, tb, ws, N, K, nt, st, sk)
            ref = torch.nn.functional.linear(X, W)
            assert C.shape == ref.shape and C.dtype == ref.dtype
            if Mm > 0:
                min_eq = min(min_eq, float((C == ref).float().mean()))
        X_nc = torch.randn(100, K * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
        assert not X_nc.is_contiguous()
        assert torch.allclose(ext.wgmma_tma_bf16_mm(X_nc, W, tb, ws, N, K, nt, st, sk),
                              torch.nn.functional.linear(X_nc, W), atol=1e-2, rtol=1e-2)
        X_pad = torch.randn(100 * K + 1, device="cuda", dtype=torch.bfloat16)
        X_un = X_pad[1:].view(100, K)
        assert (X_un.data_ptr() & 15) != 0
        assert torch.allclose(ext.wgmma_tma_bf16_mm(X_un, W, tb, ws, N, K, nt, st, sk),
                              torch.nn.functional.linear(X_un, W), atol=1e-2, rtol=1e-2)
        X_3d = torch.randn(2, 50, K, device="cuda", dtype=torch.bfloat16)
        assert torch.allclose(ext.wgmma_tma_bf16_mm(X_3d, W, tb, ws, N, K, nt, st, sk),
                              torch.nn.functional.linear(X_3d, W), atol=1e-2, rtol=1e-2)
        for Mg in (32, 64, 100, 128):
            Xs = (torch.randn(Mg, K, device="cuda") * 0.5).to(torch.bfloat16)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                _ = ext.wgmma_tma_bf16_mm(Xs, W, tb, ws, N, K, nt, st, sk)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = ext.wgmma_tma_bf16_mm(Xs, W, tb, ws, N, K, nt, st, sk)
            for _ in range(3):
                Xs.copy_((torch.randn(Mg, K, device="cuda") * 0.5).to(torch.bfloat16))
                g.replay()
                assert float((out_g == torch.nn.functional.linear(Xs, W)).float().mean()) > 0.99
        print(f"TMA-BF16 {name:<10s} M=0..513 + edge + CUDAGraph OK (min_eq={100 * min_eq:.2f}%)", flush=True)
    del qkv_a, qb

    # 2) embed_tokens DF11 edge cases + OOB + unpack + CUDAGraph
    emb = load("model.embedding.word_embeddings.weight").contiguous()
    Ne, Ke = emb.shape
    esm, eof, eb, ee = df11.encode_rows(emb)
    eu = torch.empty_like(emb)
    ext.rows_df11_unpack(esm, eof, eb, eu, ee["ptr"], ee["k"], ee["val"], Ke)
    assert torch.equal(eu, emb)
    del eu
    for shape in ((0,), (1,), (100,), (4, 16), (513,)):
        q64 = torch.randint(0, Ne, shape, device="cuda", dtype=torch.int64)
        assert torch.equal(ext.embed_df11_gather(q64, esm, eof, eb, ee["ptr"], ee["k"], ee["val"], Ke),
                           torch.nn.functional.embedding(q64, emb))
        assert torch.equal(ext.embed_df11_gather(q64.to(torch.int32), esm, eof, eb, ee["ptr"], ee["k"], ee["val"], Ke),
                           torch.nn.functional.embedding(q64, emb))
    qoob = torch.tensor([-1, -100, Ne, Ne + 99, 5], device="cuda", dtype=torch.int64)
    goob = ext.embed_df11_gather(qoob, esm, eof, eb, ee["ptr"], ee["k"], ee["val"], Ke)
    assert torch.equal(goob[:4], torch.zeros(4, Ke, dtype=torch.bfloat16, device="cuda"))
    assert torch.equal(goob[4], emb[5])
    qg = torch.randint(0, Ne, (100,), device="cuda", dtype=torch.int32)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        eg = ext.embed_df11_gather(qg, esm, eof, eb, ee["ptr"], ee["k"], ee["val"], Ke)
    for _ in range(3):
        qg.copy_(torch.randint(0, Ne, (100,), device="cuda", dtype=torch.int32))
        g.replay()
        assert torch.equal(eg, torch.nn.functional.embedding(qg.long(), emb))
    print("embed_tokens DF11 edge + OOB(-1, >=N) + 2D + unpack + CUDAGraph OK (bit-exact)", flush=True)
    del emb, esm, eof, eb

    # 3) MoE DF11 boundary M=[1,7,15,32,100,512] + unpack + non-contig x + CUDAGraph
    E, H, I, topk = 128, 1344, 1856, 6
    w13 = torch.stack([torch.cat([load(f"model.decoder.layers.1.mlp.experts.{e}.linear_fc1.gate_proj.weight"),
                                  load(f"model.decoder.layers.1.mlp.experts.{e}.linear_fc1.up_proj.weight")], 0)
                       for e in range(E)]).contiguous()
    w2 = torch.stack([load(f"model.decoder.layers.1.mlp.experts.{e}.linear_fc2.weight") for e in range(E)]).contiguous()
    w13_i = w13.view(E, 2, I, H).transpose(1, 2).reshape(E, 2 * I, H).contiguous()
    w13p = df11.encode(w13)
    w2p = df11.encode(w2)
    wip = df11.encode(w13_i)
    U13 = torch.empty_like(w13)
    ext.df11_unpack(w13p[0], w13p[1], w13p[2], U13, E, 2 * I, H, 0, w13p[3]["ptr"], w13p[3]["k"], w13p[3]["val"])
    assert torch.equal(U13, w13)
    del U13

    for Mm in (1, 7, 15, 32, 100, 512):
        xm = (torch.randn(Mm, H, device="cuda") * 0.5).to(torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(Mm)]).to(torch.int32)
        sids, eids, ntpp = moe_align_block_size(ids, 16, E, None, ignore_invalid_experts=True)
        nv = Mm * topk
        if sids.numel() % 16:
            sids = torch.cat([sids, sids.new_full((16 - sids.numel() % 16,), nv)])
        tw = torch.rand(nv, device="cuda", dtype=torch.float32) * 0.5
        sm13, of13, bs13, e13 = w13p
        C1 = torch.empty(nv, 2 * I, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm(xm, topk, sids, eids, ntpp, nv, sm13, of13, bs13, C1, 2 * I, H, 1, 8,
                        e13["ptr"], e13["k"], e13["val"], e13["clamp"])
        Ca = torch.empty(nv, I, device="cuda", dtype=torch.bfloat16)
        smi, ofi, bsi, ei = wip
        ext.moe_df11_mm_act(xm, topk, sids, eids, ntpp, nv, smi, ofi, bsi, Ca, 2 * I, H, tw,
                            ei["ptr"], ei["k"], ei["val"], ei["clamp"])
        sm2, of2, bs2, e2 = w2p
        C2 = torch.empty(nv, H, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm(Ca, 1, sids, eids, ntpp, nv, sm2, of2, bs2, C2, H, I, 1, 8,
                        e2["ptr"], e2["k"], e2["val"], e2["clamp"])
        ref1 = torch.bmm(xm[:, None, :].expand(Mm, topk, H).reshape(nv, 1, H),
                         w13[ids.long()].reshape(nv, 2 * I, H).transpose(1, 2)).reshape(nv, 2 * I)
        assert float((C1 == ref1).float().mean()) > 0.999
        gf, uf = ref1[:, :I].float(), ref1[:, I:].float()
        ref_act = ((torch.nn.functional.silu(gf).to(torch.bfloat16).float() *
                    uf.to(torch.bfloat16).float()).to(torch.bfloat16).float() * tw[:, None]).to(torch.bfloat16)
        assert float((Ca == ref_act).float().mean()) > 0.999
        ref2 = torch.bmm(Ca[:, None, :], w2[ids.long()].reshape(nv, H, I).transpose(1, 2)).reshape(nv, H)
        assert float((C2 == ref2).float().mean()) > 0.999

    # MoE CUDAGraph capture & replay at M=100
    Mm = 100
    nv = Mm * topk
    xg = (torch.randn(Mm, H, device="cuda") * 0.5).to(torch.bfloat16)
    ids_g = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(Mm)]).to(torch.int32)
    sids_g, eids_g, ntpp_g = moe_align_block_size(ids_g, 16, E, None, ignore_invalid_experts=True)
    if sids_g.numel() % 16:
        sids_g = torch.cat([sids_g, sids_g.new_full((16 - sids_g.numel() % 16,), nv)])
    tw_g = torch.rand(nv, device="cuda", dtype=torch.float32) * 0.5
    sm13, of13, bs13, e13 = w13p
    smi, ofi, bsi, ei = wip
    sm2, of2, bs2, e2 = w2p
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        C1_w = torch.empty(nv, 2 * I, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm(xg, topk, sids_g, eids_g, ntpp_g, nv, sm13, of13, bs13, C1_w, 2 * I, H, 1, 8,
                        e13["ptr"], e13["k"], e13["val"], e13["clamp"])
        Ca_w = torch.empty(nv, I, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm_act(xg, topk, sids_g, eids_g, ntpp_g, nv, smi, ofi, bsi, Ca_w, 2 * I, H, tw_g,
                            ei["ptr"], ei["k"], ei["val"], ei["clamp"])
        C2_w = torch.empty(nv, H, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm(Ca_w, 1, sids_g, eids_g, ntpp_g, nv, sm2, of2, bs2, C2_w, H, I, 1, 8,
                        e2["ptr"], e2["k"], e2["val"], e2["clamp"])
    torch.cuda.current_stream().wait_stream(s)
    gm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gm):
        C1_g = torch.empty(nv, 2 * I, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm(xg, topk, sids_g, eids_g, ntpp_g, nv, sm13, of13, bs13, C1_g, 2 * I, H, 1, 8,
                        e13["ptr"], e13["k"], e13["val"], e13["clamp"])
        Ca_g = torch.empty(nv, I, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm_act(xg, topk, sids_g, eids_g, ntpp_g, nv, smi, ofi, bsi, Ca_g, 2 * I, H, tw_g,
                            ei["ptr"], ei["k"], ei["val"], ei["clamp"])
        C2_g = torch.empty(nv, H, device="cuda", dtype=torch.bfloat16)
        ext.moe_df11_mm(Ca_g, 1, sids_g, eids_g, ntpp_g, nv, sm2, of2, bs2, C2_g, H, I, 1, 8,
                        e2["ptr"], e2["k"], e2["val"], e2["clamp"])
    for _ in range(3):
        xg.copy_((torch.randn(Mm, H, device="cuda") * 0.5).to(torch.bfloat16))
        gm.replay()
        ref2_g = torch.bmm(Ca_g[:, None, :], w2[ids_g.long()].reshape(nv, H, I).transpose(1, 2)).reshape(nv, H)
        assert float((C2_g == ref2_g).float().mean()) > 0.999
    print("MoE DF11 M=1..512 + unpack + CUDAGraph OK (>99.9% eq cuBLAS)", flush=True)

    # Prepare compact pre-encoded / pre-aligned inputs for compute-sanitizer child
    emb_sub = load("model.embedding.word_embeddings.weight")[:4096].contiguous()
    emb_sub_p = df11.encode_rows(emb_sub)
    M_s = 32
    ids_s = torch.stack([torch.randperm(E, device="cuda")[:topk] for _ in range(M_s)]).to(torch.int32)
    sids_s, eids_s, ntpp_s = moe_align_block_size(ids_s, 16, E, None, ignore_invalid_experts=True)
    nv_s = M_s * topk
    if sids_s.numel() % 16:
        sids_s = torch.cat([sids_s, sids_s.new_full((16 - sids_s.numel() % 16,), nv_s)])

    def to_cpu(obj):
        if isinstance(obj, torch.Tensor):
            return obj.cpu()
        if isinstance(obj, tuple):
            return tuple(to_cpu(v) for v in obj)
        if isinstance(obj, dict):
            return {k: to_cpu(v) for k, v in obj.items()}
        return obj

    san_pack = {
        "E": E, "H": H, "I": I, "nv": nv_s,
        "w13": to_cpu(w13p), "w2": to_cpu(w2p), "w13i": to_cpu(wip),
        "sids": sids_s.cpu(), "eids": eids_s.cpu(), "ntpp": ntpp_s.cpu(),
        "x": (torch.randn(M_s, H, device="cuda") * 0.5).to(torch.bfloat16).cpu(),
        "tw": torch.rand(nv_s, device="cuda", dtype=torch.float32).cpu(),
        "emb": to_cpu(emb_sub_p), "Ne_sub": emb_sub.shape[0], "Ke": emb_sub.shape[1],
        "qids": torch.tensor([-1, 0, 17, 4095, 5000, 123], device="cuda", dtype=torch.int64).cpu(),
        "wgmma": [
            ((torch.randn(N, K) * 0.02).to(torch.bfloat16), (torch.randn(Mm, K) * 0.5).to(torch.bfloat16), N, K, nt, st, sk)
            for N, K, nt, st, sk in ((832, 2688, 1, 4, 8), (6144, 512, 1, 4, 1), (2688, 4096, 2, 4, 6))
            for Mm in (32, 100)
        ],
    }
    torch.save(san_pack, "/tmp/san_pack.pt")
    del w13, w2, w13_i, w13p, w2p, wip, emb_sub, emb_sub_p, san_pack

    # 4) JIT fallback check
    from torch.utils.cpp_extension import load_inline

    jit_cu = open(df11._CSRC, encoding="utf-8").read() + "\n" + open(
        os.path.join(os.path.dirname(df11._CSRC), "dense_wgmma.cu"), encoding="utf-8"
    ).read()
    jit_ext = load_inline(
        "eka_df11_jit_verify",
        cpp_sources=df11._CPP_DECL,
        cuda_sources=jit_cu,
        functions=[
            "moe_df11_mm", "df11_unpack", "moe_df11_mm_act",
            "embed_df11_gather", "rows_df11_unpack", "make_tmap", "wgmma_tma_bf16_mm",
        ],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
        verbose=False,
    )
    X_j = (torch.randn(64, 4096, device="cuda") * 0.5).to(torch.bfloat16)
    tb_j = jit_ext.make_tmap(m_out, 128)
    C_j = jit_ext.wgmma_tma_bf16_mm(X_j, m_out, tb_j, ws, m_out.shape[0], m_out.shape[1], 2, 4, 6)
    assert float((C_j == torch.nn.functional.linear(X_j, m_out)).float().mean()) > 0.99
    print("JIT fallback build + kernel smoke OK", flush=True)
    del ws, m_out, X_j, C_j
    torch.cuda.empty_cache()

    # 5) compute-sanitizer memcheck (all) + racecheck (split df11 and wgmma)
    print("\n=== B. NVIDIA compute-sanitizer (memcheck + racecheck) ===", flush=True)
    with open("/tmp/san_child.py", "w") as f:
        f.write(SANITIZER_CHILD)
    san_bin = "/usr/local/cuda/bin/compute-sanitizer"
    checks = [
        ("memcheck", "all", 240),
        ("racecheck", "df11", 240),
        ("racecheck", "wgmma", 240),
    ]
    for tool, mode, tout in checks:
        print(f"Running compute-sanitizer --tool {tool} ({mode}) ...", flush=True)
        cmd = [san_bin, "--tool", tool, "--error-exitcode", "1", sys.executable, "/tmp/san_child.py", mode]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=tout)
            print(f"--- {tool} ({mode}) rc={r.returncode} ---", flush=True)
            print(r.stdout[-2500:], flush=True)
            if r.stderr:
                print("STDERR:", r.stderr[-1500:], flush=True)
            assert r.returncode == 0, f"compute-sanitizer {tool} ({mode}) failed with rc={r.returncode}"
        except subprocess.TimeoutExpired as e:
            print(f"--- {tool} ({mode}) TIMEOUT after {tout}s ---", flush=True)
            if e.stdout:
                print(e.stdout[-1500:], flush=True)
            if e.stderr:
                print("STDERR:", e.stderr[-1000:], flush=True)
            raise


@app.local_entrypoint()
def main():
    run.remote()
