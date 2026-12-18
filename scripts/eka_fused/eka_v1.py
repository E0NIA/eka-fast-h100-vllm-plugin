import functools
import math
import os
from collections import defaultdict
from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fused_moe import FusedMoEFactory
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
)
from vllm.model_executor.layers.mla import MLAModules, MultiHeadLatentAttentionWrapper
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope  # noqa: F401
from vllm.model_executor.layers.rotary_embedding.deepseek_scaling_rope import (
    DeepseekScalingRotaryEmbedding,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.deepseek_v2 import yarn_get_mscale
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    MambaStateShapes,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.sequence import IntermediateTensors

from vllm.model_executor.layers.mamba.mamba_mixer2 import Mixer2RMSNormGated
from vllm.model_executor.layers.mamba.ops.layernorm_gated import rms_norm_gated


logger = init_logger(f"vllm.{__name__}")


MAMBA_GATED_NORM_EPS = 1e-5
MAMBA_CONV_KERNEL = 4

# ---------------------------------------------------------------------------
# Batch-decode fusions (off by default: with every flag at 0 this file runs the
# stock code path unchanged).
#   EKA_FUSE_MOE=1     latent MoE block without vLLM's generic MoE runner:
#                      * one input matmul  x @ [fc1_latent | shared gate_up (| router)]^T
#                      * one output matmul [norm(routed) | act(shared)] @ [fc2_latent | shared down]^T
#                        (K-concatenated, so routed + shared come out already summed)
#                      * fused top-k (vLLM topk_sigmoid: sigmoid + bias + top-6 + renorm + scale)
#                      * routed experts called directly; router weight applied in the
#                        activation kernel (Megatron weighted_swiglu, same roundings as the
#                        Soket patch), no per-layer glue ops
#   EKA_BF16_ROUTER=1  router matmul in BF16 inside the merged input matmul (bias stays FP32)
# ---------------------------------------------------------------------------
EKA_FUSE_MOE = os.environ.get("EKA_FUSE_MOE", "0") == "1"
EKA_BF16_ROUTER = os.environ.get("EKA_BF16_ROUTER", "0") == "1"
#   EKA_DF11=1         (needs EKA_FUSE_MOE=1) routed-expert weights stored as 12.1-bit lossless-exponent packs
#                      (eka_df11_kernels.py) and multiplied by a CUDA decode-in-matmul kernel; the BF16 expert
#                      weights are freed after vLLM's post-load processing.
EKA_DF11 = EKA_FUSE_MOE and os.environ.get("EKA_DF11", "0") == "1"
EKA_DF11_MT = int(os.environ.get("EKA_DF11_MT", "1"))
EKA_DF11_WARPS = int(os.environ.get("EKA_DF11_WARPS", "8"))
# batches with more tokens than this (prefill / large mixed steps; above the largest CUDA-graph size) unpack the
# experts to BF16 scratch and use the Triton MoE instead of the 16-row packed kernel
EKA_DF11_PREFILL_M = int(os.environ.get("EKA_DF11_PREFILL_M", "512"))
#   EKA_SMALL_FUSE=1   (with EKA_DF11) gate/up rows interleaved at pack time; SiLU * up * router weight computed in
#                      the gate/up kernel's epilogue (no separate activation kernel, no gate/up intermediate)
EKA_SMALL_FUSE = EKA_DF11 and os.environ.get("EKA_SMALL_FUSE", "0") == "1"


def _install_post_load_hook() -> None:
    """Run model.eka_after_processing() right after vLLM's process_weights_after_loading."""
    import sys

    for name, mod in list(sys.modules.items()):
        if not name.startswith("vllm.model_executor.model_loader"):
            continue
        f = getattr(mod, "process_weights_after_loading", None)
        if f is None or getattr(f, "_eka_wrapped", False):
            continue

        def make(f):
            def wrapped(model, *args, **kwargs):
                out = f(model, *args, **kwargs)
                hook = getattr(model, "eka_after_processing", None)
                if hook is not None:
                    hook()
                return out
            wrapped._eka_wrapped = True
            return wrapped

        setattr(mod, "process_weights_after_loading", make(f))


if EKA_DF11:
    _install_post_load_hook()

from vllm.triton_utils import tl, triton  # noqa: E402
from vllm.utils.torch_utils import direct_register_custom_op  # noqa: E402


@triton.jit
def _eka_silu_mul_weight_kernel(X, Wt, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    # rows = (token, k) pairs; X row = [gate | up] (2N), OUT row = N.
    # Same roundings as silu_and_mul (bf16 silu, bf16 product) followed by the patch's
    # act.float() * prob -> bf16.
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = col < N
    base = row.to(tl.int64) * (2 * N)
    g = tl.load(X + base + col, mask=m, other=0.0).to(tl.float32)
    u = tl.load(X + base + N + col, mask=m, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    a = (s * u).to(tl.bfloat16).to(tl.float32)
    w = tl.load(Wt + row)
    tl.store(OUT + row.to(tl.int64) * N + col, (a * w).to(tl.bfloat16), mask=m)


def _eka_moe_routed(
    x: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
) -> torch.Tensor:
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        _prepare_expert_assignment,
        dispatch_fused_moe_kernel,
        try_get_optimal_moe_config,
    )

    M, K = x.shape
    E, N2, _ = w13.shape
    N = N2 // 2
    topk_w = torch.empty(M, top_k, dtype=torch.float32, device=x.device)
    topk_ids = torch.empty(M, top_k, dtype=torch.int32, device=x.device)
    tok_idx = torch.empty(M, top_k, dtype=torch.int32, device=x.device)
    ops.topk_sigmoid(topk_w, topk_ids, tok_idx, logits, renormalize, bias, routed_scaling_factor)

    config = try_get_optimal_moe_config(w13.size(), w2.size(), top_k, None, M)
    cache1 = torch.empty(M, top_k, N2, dtype=x.dtype, device=x.device)
    act = torch.empty(M * top_k, N, dtype=x.dtype, device=x.device)
    cache3 = torch.empty(M, top_k, K, dtype=x.dtype, device=x.device)
    sorted_ids, expert_ids, ntp = _prepare_expert_assignment(
        topk_ids, config, M, top_k, E, None, ignore_invalid_experts=True
    )
    common = dict(
        compute_type=tl.bfloat16, use_fp8_w8a8=False, use_int8_w8a8=False,
        use_int8_w8a16=False, use_int4_w4a16=False, per_channel_quant=False,
        block_shape=None, B_bias=None,
    )
    dispatch_fused_moe_kernel(x, w13, cache1, None, None, None, topk_w, sorted_ids, expert_ids,
                              ntp, False, top_k, config, **common)
    BLOCK = 1024
    _eka_silu_mul_weight_kernel[(M * top_k, triton.cdiv(N, BLOCK))](
        cache1, topk_w, act, N=N, BLOCK=BLOCK
    )
    dispatch_fused_moe_kernel(act, w2, cache3, None, None, None, topk_w, sorted_ids, expert_ids,
                              ntp, False, 1, config, **common)
    out = torch.empty_like(x)
    ops.moe_sum(cache3, out)
    return out


def _eka_moe_routed_fake(x, logits, bias, w13, w2, top_k, renormalize, routed_scaling_factor):
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="eka_moe_routed",
    op_func=_eka_moe_routed,
    fake_impl=_eka_moe_routed_fake,
)


def _eka_moe_routed_df11(
    x: torch.Tensor,
    logits: torch.Tensor,
    bias: torch.Tensor,
    sm13: torch.Tensor,
    off13: torch.Tensor,
    base13: torch.Tensor,
    sm2: torch.Tensor,
    off2: torch.Tensor,
    base2: torch.Tensor,
    n13: int,
    n2: int,
    top_k: int,
    renormalize: bool,
    routed_scaling_factor: float,
) -> torch.Tensor:
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.model_executor.models import eka_df11_kernels as df11

    M, K = x.shape
    E = sm13.shape[0]
    if M > EKA_DF11_PREFILL_M:
        # Large (prefill) batches: each expert sees hundreds of rows, so the 16-row packed kernel would re-read
        # its weights many times. Unpack once into BF16 scratch and use vLLM's tuned large-batch Triton MoE.
        ext = df11.ext()
        N13 = n13 // 2
        w13 = torch.empty(E, n13, K, dtype=x.dtype, device=x.device)
        ext.df11_unpack(sm13, off13, base13, w13, E, n13, K, int(EKA_SMALL_FUSE))
        w2 = torch.empty(E, n2, N13, dtype=x.dtype, device=x.device)
        ext.df11_unpack(sm2, off2, base2, w2, E, n2, N13, 0)
        return _eka_moe_routed(x, logits, bias, w13, w2, top_k, renormalize, routed_scaling_factor)
    topk_w = torch.empty(M, top_k, dtype=torch.float32, device=x.device)
    topk_ids = torch.empty(M, top_k, dtype=torch.int32, device=x.device)
    tok_idx = torch.empty(M, top_k, dtype=torch.int32, device=x.device)
    ops.topk_sigmoid(topk_w, topk_ids, tok_idx, logits, renormalize, bias, routed_scaling_factor)
    BM = 16 * EKA_DF11_MT
    sorted_ids, expert_ids, ntpp = moe_align_block_size(topk_ids, BM, E, None, ignore_invalid_experts=True)
    nv = M * top_k
    rem = sorted_ids.numel() % BM
    if rem:
        sorted_ids = torch.cat([sorted_ids, sorted_ids.new_full((BM - rem,), nv)])
    ext = df11.ext()
    N = n13 // 2
    act = torch.empty(nv, N, dtype=x.dtype, device=x.device)
    if EKA_SMALL_FUSE:
        ext.moe_df11_mm_act(x, top_k, sorted_ids, expert_ids, ntpp, nv, sm13, off13, base13, act, n13, K, topk_w)
    else:
        cache1 = torch.empty(nv, n13, dtype=x.dtype, device=x.device)
        ext.moe_df11_mm(x, top_k, sorted_ids, expert_ids, ntpp, nv, sm13, off13, base13, cache1, n13, K,
                        EKA_DF11_MT, EKA_DF11_WARPS)
        BLOCK = 1024
        _eka_silu_mul_weight_kernel[(nv, triton.cdiv(N, BLOCK))](cache1, topk_w, act, N=N, BLOCK=BLOCK)
    cache3 = torch.empty(nv, n2, dtype=x.dtype, device=x.device)
    ext.moe_df11_mm(act, 1, sorted_ids, expert_ids, ntpp, nv, sm2, off2, base2, cache3, n2, N,
                    EKA_DF11_MT, EKA_DF11_WARPS)
    out = torch.empty_like(x)
    ops.moe_sum(cache3.view(M, top_k, n2), out)
    return out


def _eka_moe_routed_df11_fake(x, logits, bias, sm13, off13, base13, sm2, off2, base2, n13, n2, top_k,
                              renormalize, routed_scaling_factor):
    return torch.empty_like(x)


direct_register_custom_op(
    op_name="eka_moe_routed_df11",
    op_func=_eka_moe_routed_df11,
    fake_impl=_eka_moe_routed_df11_fake,
)



def _rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f = x.float()
    x_f = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (weight.float() * x_f).to(x.dtype)


class EkaRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return _rms_norm_fp32(x, self.weight, self.variance_epsilon)
        x = x + residual
        return _rms_norm_fp32(x, self.weight, self.variance_epsilon), x

    def extra_repr(self) -> str:
        return f"hidden_size={self.weight.numel()}, eps={self.variance_epsilon}"


class EkaMixer2RMSNormGated(Mixer2RMSNormGated):

    @classmethod
    def enabled(cls) -> bool:

        return True

    def forward_native(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        assert self.use_rms_norm
        assert self.n_groups % self.tp_size == 0, (
            "Eka gated norm requires TP size to divide mamba_num_groups"
        )
        input_dtype = x.dtype
        x = x.float() * nn.functional.silu(gate.float())
        *prefix_dims, hidden_dim = x.shape
        x = x.view(*prefix_dims, hidden_dim // self.group_size, self.group_size)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        x = x.view(*prefix_dims, hidden_dim)
        return (self.weight.float() * x).to(input_dtype)

    def forward_cuda(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        assert self.n_groups % self.tp_size == 0, (
            "Eka gated norm requires TP size to divide mamba_num_groups"
        )
        return rms_norm_gated(
            x,
            self.weight,
            bias=None,
            z=gate,
            eps=self.variance_epsilon,
            group_size=self.group_size,
            norm_before_gate=False,
        )


class EkaV1MambaDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        intermediate_size = config.mamba_num_heads * config.mamba_head_dim
        self.norm = EkaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = MambaMixer2(
            hidden_size=config.hidden_size,
            ssm_state_size=config.mamba_state_dim,
            conv_kernel_size=MAMBA_CONV_KERNEL,
            intermediate_size=intermediate_size,
            use_conv_bias=True,
            use_bias=False,
            n_groups=config.mamba_num_groups,
            num_heads=config.mamba_num_heads,
            head_dim=config.mamba_head_dim,
            rms_norm_eps=MAMBA_GATED_NORM_EPS,
            activation="silu",
            model_config=model_config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.mixer",
        )
        self.mixer.norm = EkaMixer2RMSNormGated(
            intermediate_size,
            config.mamba_num_groups,
            use_rms_norm=True,
            eps=MAMBA_GATED_NORM_EPS,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        return self.mixer(hidden_states), residual


# ---------------------------------------------------------------------------
# Latent MoE (pattern ``E``)
# ---------------------------------------------------------------------------


class EkaV1SharedExpertMLP(nn.Module):
    """HF ``SharedExpertMLP``: SwiGLU on the full hidden size, never router-weighted."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=False,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.gate_up_proj(x)
        x, _ = self.down_proj(self.act_fn(x))
        return x


class _LatentProjThenNorm(nn.Module):
    """Routed-input transform: ``fc1_latent_proj`` then ``fc1_latent_norm``."""

    def __init__(self, proj: nn.Module, norm: nn.Module) -> None:
        super().__init__()
        # Held in a tuple so the modules stay owned (and loaded) by EkaV1MoE.
        self._mods = (proj, norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj, norm = self._mods
        return norm(proj(x)[0])


class _LatentNormThenProj(nn.Module):
    """Routed-output transform: ``fc2_latent_norm`` then ``fc2_latent_proj``.

    The norm is non-linear, so the runner must all-reduce partial expert
    outputs before applying it (``reduce_commutative`` stays False).
    """

    def __init__(self, norm: nn.Module, proj: nn.Module) -> None:
        super().__init__()
        self._mods = (norm, proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm, proj = self._mods
        return proj(norm(x))[0]


def eka_hf_topk(
    hidden_states: torch.Tensor,
    gating_output: torch.Tensor,
    topk: int,
    renormalize: bool,
    *,
    e_score_correction_bias: torch.Tensor,
    routed_scaling_factor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF ``TopKRouter`` (n_group = topk_group = 1), same ops in the same order, fp32:
    sigmoid -> top-k on score + correction bias (sorted, HF's slot order) -> weights =
    unbiased scores -> / (sum + 1e-20) -> x routed_scaling_factor."""
    scores = torch.sigmoid(gating_output.float())
    choice = scores + e_score_correction_bias.float().unsqueeze(0)
    topk_ids = torch.topk(choice, k=topk, dim=-1, sorted=True)[1]
    topk_weights = scores.gather(1, topk_ids)
    if renormalize:
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    return topk_weights * routed_scaling_factor, topk_ids


class EkaV1MoE(nn.Module):
    """HF ``MoELayer`` + ``TopKRouter``.

    Router: fp32 logits (fp32 weight and input, as HF ``F.linear(x.float(), W.float())``)
    -> ``eka_hf_topk``. Routed experts run in the latent
    space (proj + norm in, norm + proj out); shared experts see the full hidden
    state and are added unweighted.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert config.scoring_func == "sigmoid"
        assert config.topk_method == "noaux_tc"
        assert config.n_group == 1 and config.topk_group == 1, "eka_hf_topk: no groups"
        latent_size = config.moe_latent_size

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.n_routed_experts,
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            prefix=f"{prefix}.gate",
        )
        # Must stay fp32: in bf16 every bias (~38.0x) rounds to the same value.
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )

        self.shared_experts = EkaV1SharedExpertMLP(
            config.hidden_size,
            config.moe_intermediate_size * config.n_shared_experts,
            quant_config=quant_config,
            prefix=f"{prefix}.shared_experts",
        )

        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1_latent_proj",
        )
        self.fc1_latent_norm = EkaRMSNorm(latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_norm = EkaRMSNorm(latent_size, eps=config.rms_norm_eps)
        self.fc2_latent_proj = ReplicatedLinear(
            latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )

        self.experts = FusedMoEFactory(
            shared_experts=self.shared_experts,
            num_experts=config.n_routed_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=latent_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            custom_routing_function=functools.partial(
                eka_hf_topk,
                e_score_correction_bias=self.gate.e_score_correction_bias,
                routed_scaling_factor=config.routed_scaling_factor,
            ),
            activation="silu",
            routed_input_transform=_LatentProjThenNorm(
                self.fc1_latent_proj, self.fc1_latent_norm
            ),
            routed_output_transform=_LatentNormThenProj(
                self.fc2_latent_norm, self.fc2_latent_proj
            ),
            # eka_hf_topk scales the top-k weights (HF), not the output.
            # HF MLP: router weight on the SwiGLU activation before fc2 (weighted_swiglu).
            apply_router_weight_on_activation=True,
            router_logits_dtype=torch.float32,
        )

        self.fused = EKA_FUSE_MOE
        self.bf16_router = EKA_BF16_ROUTER
        self.latent_size = latent_size
        self.shared_inter = config.moe_intermediate_size * config.n_shared_experts
        self.top_k = config.num_experts_per_tok
        self.renormalize = bool(config.norm_topk_prob)
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.df11 = EKA_DF11
        self.df11_ready = False

    @torch.no_grad()
    def build_df11(self) -> int:
        """Pack the routed-expert weights (after vLLM's post-load processing) and free the BF16 copies."""
        from vllm.model_executor.models import eka_df11_kernels as df11

        rex = self.experts.routed_experts
        w13, w2 = rex.w13_weight.data, rex.w2_weight.data
        self.n13, self.n2 = int(w13.shape[1]), int(w2.shape[1])
        if EKA_SMALL_FUSE:                                     # [gate; up] -> [g0, u0, g1, u1, ...]
            E_, N_, K_ = w13.shape
            w13 = w13.view(E_, 2, N_ // 2, K_).transpose(1, 2).reshape(E_, N_, K_)
        sm13, off13, b13, e1 = df11.encode(w13)
        sm2, off2, b2, e2 = df11.encode(w2)
        for nm, t in (("df_sm13", sm13), ("df_off13", off13), ("df_b13", b13), ("df_sm2", sm2),
                      ("df_off2", off2), ("df_b2", b2)):
            self.register_buffer(nm, t, persistent=False)
        rex.w13_weight.data = torch.empty(0, dtype=w13.dtype, device=w13.device)
        rex.w2_weight.data = torch.empty(0, dtype=w2.dtype, device=w2.device)
        self.df11_ready = True
        return e1 + e2

    @torch.no_grad()
    def build_fused(self) -> None:
        """After loading: concatenate the matmuls that share an input / an output.

        The original parameters become views of (w_in) or are dropped for (w_out) the fused
        tensors, so no weight memory is duplicated."""
        if not self.fused:
            return
        L, I2 = self.latent_size, 2 * self.shared_inter
        fc1 = self.fc1_latent_proj.weight
        gu = self.shared_experts.gate_up_proj.weight
        parts = [fc1.data, gu.data]
        if self.bf16_router:
            parts.append(self.gate.weight.data.to(fc1.dtype))
        w_in = torch.cat(parts, 0).contiguous()
        self.register_buffer("w_in", w_in, persistent=False)
        fc1.data = w_in[:L]
        gu.data = w_in[L : L + I2]
        fc2 = self.fc2_latent_proj.weight
        dn = self.shared_experts.down_proj.weight
        w_out = torch.cat([fc2.data, dn.data], 1).contiguous()
        self.register_buffer("w_out", w_out, persistent=False)
        fc2.data = w_out[:, :L]
        dn.data = w_out[:, L:]

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self.fused:
            router_logits, _ = self.gate(hidden_states.float())
            return self.experts(hidden_states=hidden_states, router_logits=router_logits)
        L, I = self.latent_size, self.shared_inter
        y = torch.nn.functional.linear(hidden_states, self.w_in)
        lat = y[:, :L]
        g = y[:, L : L + I]
        u = y[:, L + I : L + 2 * I]
        if self.bf16_router:
            logits = y[:, L + 2 * I :].float().contiguous()
        else:
            logits = torch.nn.functional.linear(hidden_states.float(), self.gate.weight)
        lat_n = _rms_norm_fp32(lat, self.fc1_latent_norm.weight,
                               self.fc1_latent_norm.variance_epsilon).contiguous()
        if self.df11:
            routed = torch.ops.vllm.eka_moe_routed_df11(
                lat_n, logits, self.gate.e_score_correction_bias,
                self.df_sm13, self.df_off13, self.df_b13, self.df_sm2, self.df_off2, self.df_b2,
                self.n13, self.n2, self.top_k, self.renormalize, self.routed_scaling_factor,
            )
        else:
            routed = torch.ops.vllm.eka_moe_routed(
                lat_n, logits, self.gate.e_score_correction_bias,
                self.experts.routed_experts.w13_weight, self.experts.routed_experts.w2_weight,
                self.top_k, self.renormalize, self.routed_scaling_factor,
            )
        r_n = _rms_norm_fp32(routed, self.fc2_latent_norm.weight,
                             self.fc2_latent_norm.variance_epsilon)
        z = torch.cat([r_n, torch.nn.functional.silu(g) * u], dim=-1)
        return torch.nn.functional.linear(z, self.w_out)


class EkaV1MoEDecoderLayer(nn.Module):
    """HF ``MoETransformerLayer``: ``pre_mlp_layernorm`` + latent MoE + residual."""

    def __init__(
        self,
        config,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.norm = EkaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = EkaV1MoE(
            config, quant_config=quant_config, prefix=f"{prefix}.mixer"
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        return self.mixer(hidden_states), residual


# ---------------------------------------------------------------------------
# MLA attention (pattern ``*``)
# ---------------------------------------------------------------------------


def _deepseek_yarn_rope_parameters(config) -> dict:
    rs = config.rope_scaling
    rope_type = rs.get("rope_type", rs.get("type"))
    assert rope_type == "yarn", f"Eka MLA expects yarn RoPE, got {rope_type!r}"
    return {
        "rope_type": "deepseek_yarn",
        "rope_theta": config.rope_theta,
        "factor": rs["factor"],
        "original_max_position_embeddings": rs["original_max_position_embeddings"],
        "beta_fast": rs.get("beta_fast", 32),
        "beta_slow": rs.get("beta_slow", 1),
        "mscale": rs.get("mscale", 1),
        "mscale_all_dim": rs.get("mscale_all_dim", 0),
    }

def _hf_yarn_find_correction_dim(num_rotations, dim, base=10000, max_position_embeddings=2048):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _hf_yarn_find_correction_range(low_rot, high_rot, dim, base=10000, max_position_embeddings=2048):
    low = math.floor(_hf_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_hf_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)  # Clamp values just in case


def _hf_yarn_get_mscale(scale=1, mscale=1):
    if scale <= 1:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def _hf_yarn_linear_ramp_mask(min, max, dim):
    if min == max:
        max += 0.001  # Prevent singularity
    # HF builds this on the CPU (no device given, default device CPU). vLLM creates the
    # model under torch.device("cuda"), where the division by a scalar is done as a
    # multiply by the reciprocal and the frequency-16 ramp value comes out one fp32 ulp
    # off -> sin(491, 16) rounds to the other bf16 neighbour. Pin it to the CPU like HF.
    linear_func = (torch.arange(dim, dtype=torch.float32, device="cpu") - min) / (max - min)
    return torch.clamp(linear_func, 0, 1)


class EkaV1YarnRotaryEmbedding(DeepseekScalingRotaryEmbedding):

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
        *,
        beta_fast: int = 32,
        beta_slow: int = 1,
        mscale: float = 1,
        mscale_all_dim: float = 0,
    ) -> None:
        # HF: _mscale = yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim)
        self.hf_mscale = float(
            _hf_yarn_get_mscale(scaling_factor, mscale)
            / _hf_yarn_get_mscale(scaling_factor, mscale_all_dim)
        )
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style,
            scaling_factor, dtype, beta_fast=beta_fast, beta_slow=beta_slow,
            mscale=mscale, mscale_all_dim=mscale_all_dim,
        )
        if self.use_flashinfer:
            # FlashInfer keeps an fp32 table and rotates in fp32; HF rotates in bf16.
            self.use_flashinfer = False
            self.cos_sin_cache = self.cos_sin_cache.to(dtype)

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        # HF YarnRotaryEmbedding._set_cos_sin_cache, on the GPU like HF (device=x.device)
        dim = self.rotary_dim
        device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
        freq_extra = 1.0 / (
            self.base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        freq_inter = 1.0 / (
            self.scaling_factor
            * self.base ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim)
        )
        low, high = _hf_yarn_find_correction_range(
            self.beta_fast, self.beta_slow, dim, self.base, self.max_position_embeddings
        )
        inv_freq_mask = 1.0 - _hf_yarn_linear_ramp_mask(low, high, dim // 2).to(
            device=device, dtype=torch.float32
        )
        inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask
        # HF builds up to the running kv length; every position's row is the same, so
        # build all of original_max_position_embeddings * factor once.
        t = torch.arange(
            int(self.max_position_embeddings * self.scaling_factor), device=device, dtype=torch.float32
        )
        freqs = torch.outer(t, inv_freq)
        # HF: emb = cat(freqs, freqs); cos/sin(emb) * _mscale. vLLM keeps one half of each.
        return torch.cat((freqs.cos() * self.hf_mscale, freqs.sin() * self.hf_mscale), dim=-1)


class EkaV1FusedQkvAProjLinear(MergedColumnParallelLinear):

    def __init__(
        self,
        input_size: int,
        output_size: list[int],
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            input_size,
            output_size,
            bias=False,
            quant_config=quant_config,
            disable_tp=True,
            prefix=prefix,
        )


class EkaV1MLAAttention(nn.Module):

    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        assert not config.rotary_interleaved
        assert not getattr(config, "value_residual_subtraction", False), (
            "VRS is not implemented"
        )
        hidden_size = config.hidden_size
        num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        assert self.q_lora_rank is not None

        tp_size = get_tensor_model_parallel_world_size()
        assert num_heads % tp_size == 0
        num_local_heads = num_heads // tp_size

        # Order matters: shard 0 = linear_q_down_proj, shard 1 = linear_kv_down_proj.
        self.fused_qkv_a_proj = EkaV1FusedQkvAProjLinear(
            hidden_size,
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            quant_config=quant_config,
            prefix=f"{prefix}.fused_qkv_a_proj",
        )
        # HF: RMSNorm(q_lora_rank) / RMSNorm(kv_lora_rank) with the class default
        # eps=1e-6 (not read from config).
        self.q_a_layernorm = EkaRMSNorm(self.q_lora_rank, eps=1e-6)
        self.q_b_proj = ColumnParallelLinear(
            self.q_lora_rank,
            num_heads * qk_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.q_b_proj",
        )
        self.kv_a_layernorm = EkaRMSNorm(self.kv_lora_rank, eps=1e-6)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.kv_b_proj",
        )
        self.o_proj = RowParallelLinear(
            num_heads * self.v_head_dim,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        
        rope_parameters = _deepseek_yarn_rope_parameters(config)
        self.rotary_emb = EkaV1YarnRotaryEmbedding(
            self.qk_rope_head_dim,
            self.qk_rope_head_dim,
            rope_parameters["original_max_position_embeddings"],
            rope_parameters["rope_theta"],
            False,
            rope_parameters["factor"],
            torch.get_default_dtype(),
            beta_fast=rope_parameters["beta_fast"],
            beta_slow=rope_parameters["beta_slow"],
            mscale=rope_parameters["mscale"],
            mscale_all_dim=rope_parameters["mscale_all_dim"],
        )

        # HF: softmax_scale = q_head_dim**-0.5 * mscale(factor, mscale_all_dim)**2
        scaling = qk_head_dim**-0.5
        if rope_parameters["mscale_all_dim"]:
            mscale = yarn_get_mscale(
                rope_parameters["factor"], float(rope_parameters["mscale_all_dim"])
            )
            scaling = scaling * mscale * mscale

        self.mla_attn = MultiHeadLatentAttentionWrapper(
            hidden_size,
            num_local_heads,
            scaling,
            self.qk_nope_head_dim,
            self.qk_rope_head_dim,
            self.v_head_dim,
            self.q_lora_rank,
            self.kv_lora_rank,
            MLAModules(
                kv_a_layernorm=self.kv_a_layernorm,
                kv_b_proj=self.kv_b_proj,
                rotary_emb=self.rotary_emb,
                o_proj=self.o_proj,
                fused_qkv_a_proj=self.fused_qkv_a_proj,
                kv_a_proj_with_mqa=None,
                q_a_layernorm=self.q_a_layernorm,
                q_b_proj=self.q_b_proj,
                q_proj=None,
                indexer=None,
                is_sparse=False,
                topk_indices_buffer=None,
            ),
            cache_config,
            quant_config,
            prefix,
        )

        self.reference = os.environ.get("EKA_MLA_REFERENCE", "0") == "1"
        if self.reference:
            assert tp_size == 1, "EKA_MLA_REFERENCE needs TP=1"
        self.num_local_heads = num_local_heads
        # HF: softmax_scale = q_head_dim**-0.5 * yarn_get_mscale(factor, mscale_all_dim)**2
        self.hf_softmax_scale = qk_head_dim ** (-0.5)
        if rope_parameters["mscale_all_dim"]:
            m = _hf_yarn_get_mscale(rope_parameters["factor"], rope_parameters["mscale_all_dim"])
            self.hf_softmax_scale = self.hf_softmax_scale * m * m
        self._ref_k: torch.Tensor | None = None
        self._ref_v: torch.Tensor | None = None

    def forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.reference:
            return self._forward_reference(positions, hidden_states)
        return self.mla_attn(positions, hidden_states)

    @staticmethod
    def _hf_rope_order(x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x[..., 0::2], x[..., 1::2]), dim=-1)

    def _forward_reference(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        """HF modeling_eka MLASelfAttention.forward (eager) for one sequence."""
        assert not torch.compiler.is_compiling(), "EKA_MLA_REFERENCE needs --enforce-eager"
        T, H = hidden_states.shape[0], self.num_local_heads
        nope, rope, v_dim = self.qk_nope_head_dim, self.qk_rope_head_dim, self.v_head_dim
        qkv_lora = self.fused_qkv_a_proj(hidden_states)[0]
        q_c, kv_lora = qkv_lora.split([self.q_lora_rank, self.kv_lora_rank + rope], dim=-1)
        q = self.q_b_proj(self.q_a_layernorm(q_c))[0].view(T, H, nope + rope)
        kv_c, k_pe = kv_lora.split([self.kv_lora_rank, rope], dim=-1)
        # HF linear_kv_up_proj(kv_layernorm(compressed_kv)) -> per head [k_nope | value]
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_c))[0].view(T, H, nope + v_dim)
        k_nope, value = kv.split([nope, v_dim], dim=-1)
        q_pe, k_pe = self.rotary_emb(positions, q[..., nope:], k_pe.unsqueeze(1))

        # HF layout (bsz=1, heads, q_len, dim); rope part in HF's order
        query = torch.cat((q[..., :nope], self._hf_rope_order(q_pe)), dim=-1).transpose(0, 1).unsqueeze(0)
        key = torch.cat(
            (k_nope, self._hf_rope_order(k_pe).expand(T, H, rope)), dim=-1
        ).transpose(0, 1).unsqueeze(0)
        value = value.transpose(0, 1).unsqueeze(0)
        # HF DynamicLayer.update: torch.cat along the sequence; a pass at position 0 starts over
        if int(positions[0]) == 0 or self._ref_k is None:
            self._ref_k, self._ref_v = key, value
        else:
            assert int(positions[0]) == self._ref_k.shape[2], "EKA_MLA_REFERENCE: one sequence only"
            self._ref_k = torch.cat([self._ref_k, key], dim=-2)
            self._ref_v = torch.cat([self._ref_v, value], dim=-2)
        key_states, value_states = self._ref_k, self._ref_v
        kv_len = key_states.shape[-2]

        attn_weights = torch.matmul(query.float(), key_states.transpose(2, 3).float()) * float(
            self.hf_softmax_scale
        )
        causal = torch.triu(
            torch.full((T, kv_len), torch.finfo(torch.float32).min, device=attn_weights.device,
                       dtype=torch.float32),
            diagonal=1 + kv_len - T,
        )
        attn_weights = attn_weights + causal.view(1, 1, T, kv_len)
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(T, H * v_dim)
        return self.o_proj(attn_output)[0]


class EkaV1AttentionDecoderLayer(nn.Module):
    """HF ``TransformerLayer(include_mlp=False)``: ``input_layernorm`` + MLA + residual."""

    def __init__(
        self,
        config,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.norm = EkaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = EkaV1MLAAttention(
            config,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.mixer",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, residual = self.norm(hidden_states, residual)
        return self.mixer(positions, hidden_states), residual


LAYER_TYPES: dict[str, type[nn.Module]] = {
    "M": EkaV1MambaDecoderLayer,
    "E": EkaV1MoEDecoderLayer,
    "*": EkaV1AttentionDecoderLayer,
}


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
    }
)
class EkaV1Model(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        model_config = vllm_config.model_config
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config

        pattern = config.hybrid_override_pattern
        assert len(pattern) == config.num_hidden_layers, (
            f"hybrid_override_pattern has {len(pattern)} slots, "
            f"num_hidden_layers is {config.num_hidden_layers}"
        )
        unsupported = set(pattern) - set(LAYER_TYPES)
        if unsupported:
            raise ValueError(f"Unsupported Eka layer types: {sorted(unsupported)}")

        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)

        def get_layer(prefix: str) -> nn.Module:
            layer_idx = int(prefix.rsplit(".", 1)[1])
            return LAYER_TYPES[pattern[layer_idx]](
                config=config,
                layer_idx=layer_idx,
                model_config=model_config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            len(pattern), get_layer, prefix=f"{prefix}.layers"
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )
        self.norm_f = EkaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            hidden_states = (
                inputs_embeds
                if inputs_embeds is not None
                else self.embed_input_ids(input_ids)
            )
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions=positions, hidden_states=hidden_states, residual=residual
            )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm_f(hidden_states, residual)
        return hidden_states


# Megatron checkpoint -> vLLM parameter names.
_TOP_LEVEL_RENAMES = {
    "model.embedding.word_embeddings.weight": "model.embed_tokens.weight",
    "model.decoder.final_norm.weight": "model.norm_f.weight",
    "output_layer.weight": "lm_head.weight",
}
_LAYER_PREFIX = "model.decoder.layers."
# (checkpoint suffix inside a layer, vLLM suffix, merged-linear shard id)
_LAYER_RENAMES: list[tuple[str, str, int | None]] = [
    # M: the TE fused pre-norm weight is the layer norm.
    ("mixer.in_proj.layer_norm_weight", "norm.weight", None),
    ("mixer.in_proj.weight.z", "mixer.in_proj.weight", 0),
    ("mixer.in_proj.weight.x", "mixer.in_proj.weight", 1),
    ("mixer.in_proj.weight.B", "mixer.in_proj.weight", 2),
    ("mixer.in_proj.weight.C", "mixer.in_proj.weight", 3),
    ("mixer.in_proj.weight.dt", "mixer.in_proj.weight", 4),
    ("mixer.conv1d.weight.x", "mixer.conv1d.weight", 0),
    ("mixer.conv1d.weight.B", "mixer.conv1d.weight", 1),
    ("mixer.conv1d.weight.C", "mixer.conv1d.weight", 2),
    ("mixer.conv1d.bias.x", "mixer.conv1d.bias", 0),
    ("mixer.conv1d.bias.B", "mixer.conv1d.bias", 1),
    ("mixer.conv1d.bias.C", "mixer.conv1d.bias", 2),
    ("mixer.A_log", "mixer.A", None),  # loader applies -exp(A_log.float())
    # E
    ("pre_mlp_layernorm.weight", "norm.weight", None),
    ("mlp.router.weight", "mixer.gate.weight", None),
    ("mlp.router.e_score_correction_bias", "mixer.gate.e_score_correction_bias", None),
    ("mlp.shared_experts.linear_fc1.gate_proj.weight", "mixer.shared_experts.gate_up_proj.weight", 0),
    ("mlp.shared_experts.linear_fc1.up_proj.weight", "mixer.shared_experts.gate_up_proj.weight", 1),
    ("mlp.shared_experts.linear_fc2.weight", "mixer.shared_experts.down_proj.weight", None),
    # *
    ("input_layernorm.weight", "norm.weight", None),
    ("self_attention.linear_q_down_proj.weight", "mixer.fused_qkv_a_proj.weight", 0),
    ("self_attention.linear_kv_down_proj.weight", "mixer.fused_qkv_a_proj.weight", 1),
    ("self_attention.q_layernorm.weight", "mixer.q_a_layernorm.weight", None),
    ("self_attention.kv_layernorm.weight", "mixer.kv_a_layernorm.weight", None),
    ("self_attention.linear_q_up_proj.weight", "mixer.q_b_proj.weight", None),
    ("self_attention.linear_kv_up_proj.weight", "mixer.kv_b_proj.weight", None),
    ("self_attention.linear_proj.weight", "mixer.o_proj.weight", None),
]
# Substring renames for everything else under ``mlp.`` (latent proj/norm, experts).
_MLP_SUBSTR_RENAMES = [
    ("mlp.", "mixer."),
    ("linear_fc1.gate_proj", "gate_proj"),
    ("linear_fc1.up_proj", "up_proj"),
    ("linear_fc2", "down_proj"),
]


def remap_checkpoint_name(name: str) -> tuple[str, int | None] | None:
    """Map a Megatron/HF-export Eka weight name to ``(vllm_name, shard_id)``.

    Returns None for weights vLLM does not load (the MTP head).
    """
    if name.startswith("mtp."):
        return None
    if name in _TOP_LEVEL_RENAMES:
        return _TOP_LEVEL_RENAMES[name], None
    if not name.startswith(_LAYER_PREFIX):
        raise ValueError(f"Unexpected Eka checkpoint weight: {name}")

    layer_idx, _, rest = name[len(_LAYER_PREFIX) :].partition(".")
    out_prefix = f"model.layers.{layer_idx}."
    for ckpt_suffix, vllm_suffix, shard_id in _LAYER_RENAMES:
        if rest == ckpt_suffix:
            return out_prefix + vllm_suffix, shard_id
    if rest.startswith("mlp."):
        for old, new in _MLP_SUBSTR_RENAMES:
            rest = rest.replace(old, new, 1)
        return out_prefix + rest, None
    # Remaining Mamba params keep their names: D, dt_bias, norm.weight, out_proj.weight.
    if rest.startswith("mixer."):
        return out_prefix + rest, None
    raise ValueError(f"Unexpected Eka checkpoint weight: {name}")


class EkaV1ForCausalLM(nn.Module, HasInnerState, IsHybrid, SupportsPP):
    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        cache_config = vllm_config.cache_config
        if cache_config.use_replayssm:
            raise NotImplementedError("Eka-V1 does not support ReplaySSM")
        return MambaStateDtypeCalculator.mamba2_state_dtype(
            vllm_config.model_config.dtype,
            cache_config.mamba_cache_dtype,
            cache_config.mamba_ssm_cache_dtype,
        )

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config: VllmConfig) -> MambaStateShapes:
        hf_config = vllm_config.model_config.hf_config
        return MambaStateShapeCalculator.mamba2_state_shape(
            intermediate_size=hf_config.mamba_num_heads * hf_config.mamba_head_dim,
            tp_world_size=vllm_config.parallel_config.tensor_parallel_size,
            n_groups=hf_config.mamba_num_groups,
            num_heads=hf_config.mamba_num_heads,
            head_dim=hf_config.mamba_head_dim,
            state_size=hf_config.mamba_state_dim,
            conv_kernel=MAMBA_CONV_KERNEL,
            num_spec=vllm_config.num_speculative_tokens,
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, MambaStateCopyFunc]:
        return MambaStateCopyFuncCalculator.mamba2_state_copy_func()

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config = vllm_config.model_config.hf_config
        self.config = config
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.model = EkaV1Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    @torch.no_grad()
    def eka_after_processing(self) -> None:
        if getattr(self, "_eka_after_done", False):
            return
        self._eka_after_done = True
        if not EKA_DF11:
            return
        import time

        from vllm.model_executor.models import eka_df11_kernels as df11

        t0 = time.time()
        df11.ext()                                 # compile the CUDA extension now, not inside the first forward
        t1 = time.time()
        free0 = torch.cuda.mem_get_info()[0]
        esc, n = 0, 0
        for module in self.modules():
            if isinstance(module, EkaV1MoE) and module.df11:
                esc += module.build_df11()
                n += 1
                torch.cuda.empty_cache()
        free1 = torch.cuda.mem_get_info()[0]
        logger.info("EKA DF11: %d MoE layers packed (12.1 bits/weight), %d escapes clamped, %.1f GiB freed, "
                    "ext build %.0f s, packing %.0f s, MT=%d warps=%d small_fuse=%s", n, esc,
                    (free1 - free0) / 2**30, t1 - t0, time.time() - t1, EKA_DF11_MT, EKA_DF11_WARPS, EKA_SMALL_FUSE)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remapped() -> Iterable[tuple[str, torch.Tensor]]:
            for name, tensor in weights:
                mapped = remap_checkpoint_name(name)
                if mapped is None:
                    continue
                new_name, shard_id = mapped
                if shard_id is not None:
                    # Merged linears read the shard id off the tensor.
                    tensor.shard_id = shard_id
                yield new_name, tensor

        loaded = AutoWeightsLoader(self).load_weights(remapped())
        n_fused = 0
        for module in self.modules():
            if isinstance(module, EkaV1MoE) and module.fused:
                module.build_fused()
                n_fused += 1
        if n_fused:
            logger.info("EKA fusions: %d MoE blocks fused (bf16 router=%s)", n_fused, EKA_BF16_ROUTER)
        if os.environ.get("EKA_PRINT_ARCH", "1") != "0" and get_tensor_model_parallel_rank() == 0:
            log_architecture(self)
        return loaded


def log_architecture(model: nn.Module) -> None:
    """Log the module tree and a per-class parameter table (``EKA_PRINT_ARCH=0`` disables).

    Counts are for this rank's shards: with TP>1 multiply sharded weights by the TP size.
    """
    own: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # class -> [instances, own params]
    for module in model.modules():
        entry = own[type(module).__name__]
        entry[0] += 1
        entry[1] += sum(p.numel() for p in module.parameters(recurse=False))
    rows = sorted(own.items(), key=lambda kv: -kv[1][1])
    total = sum(p.numel() for p in model.parameters())
    lines = [f"{'class':<40} {'count':>6} {'params':>16}", "-" * 64]
    lines += [f"{name:<40} {n:>6} {p:>16,}" for name, (n, p) in rows if p]
    lines += ["-" * 64, f"{'total':<40} {'':>6} {total:>16,}"]
    tp, pp = get_tensor_model_parallel_world_size(), get_pp_group().rank_in_group
    text = (
        f"Eka-V1 architecture (TP={tp}, PP rank {pp}):\n{model}\n\nParameters by class "
        f"(own parameters, excluding children):\n" + "\n".join(lines)
    )
    logger.info("%s", text)
    # EKA_ARCH_FILE=path also writes the tree there without log prefixes (chat/serve_vllm.sh sets it).
    arch_file = os.environ.get("EKA_ARCH_FILE")
    if arch_file:
        try:
            os.makedirs(os.path.dirname(os.path.abspath(arch_file)), exist_ok=True)
            with open(arch_file, "w") as f:
                f.write(text + "\n")
            logger.info("Eka-V1 architecture written to %s", arch_file)
        except OSError as e:
            logger.warning("Could not write EKA_ARCH_FILE=%s: %s", arch_file, e)
