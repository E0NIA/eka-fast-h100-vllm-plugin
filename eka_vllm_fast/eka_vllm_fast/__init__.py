"""eka_vllm_fast -- vLLM plugin: faster batch decoding for Soket EKA-1 (BF16 maths, lossless-exponent expert weights).

Installed with pip, vLLM loads it in every process through the `vllm.general_plugins` entry point, and it registers
`eka_vllm_fast.model:EkaV1ForCausalLM` for the `EkaV1ForCausalLM` architecture (replacing the class from Soket's
hotpatch, which must still be installed: its vLLM core changes -- weighted SwiGLU in the MoE config, Mamba prefill
kernels -- are used here).

Everything is off unless asked for, e.g.
    vllm serve <EKA-1> --trust-remote-code --dtype bfloat16 --additional-config '{"eka_fast": true}'
Keys (additional-config, or EKA_* environment variables):
    eka_fast           shorthand: eka_fuse_moe + eka_bf16_router + eka_df11 + eka_small_fuse + eka_embed_df11 + eka_tma_bf16
    eka_fuse_moe       latent MoE block without vLLM's generic MoE runner (merged input/output matmuls,
                       fused top-k, direct expert kernels)
    eka_bf16_router    router matmul in BF16 inside the merged input matmul (correction bias stays FP32)
    eka_df11           routed experts stored at 12.1 bits/weight (sign+mantissa byte, 4-bit exponent offset per weight,
                       base exponent per 64-weight run) and multiplied by a CUDA decode-in-matmul kernel
    eka_df11_prefill_m batches with more tokens than this unpack experts/dense to BF16 scratch (512)
    eka_small_fuse     SiLU * up * router weight computed in the gate/up kernel's epilogue
    eka_embed_df11     lossless DF11 row-wise compression + CUDA gather for embed_tokens (~332 MB saved)
    eka_tma_bf16       selective Hopper TMA WGMMA BF16 on dense layers where it beats cuBLAS
Tested with vLLM 0.31.0 on H100 80GB.
"""

__version__ = "0.2.0"


def register() -> None:
    """vllm.general_plugins entry point. Only registers the class (lazy import by path); the model module installs
    its post-load hook from the model's __init__, and packs at first forward if that hook never fires."""
    from vllm import ModelRegistry

    ModelRegistry.register_model("EkaV1ForCausalLM", "eka_vllm_fast.model:EkaV1ForCausalLM")
