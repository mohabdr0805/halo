"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, the mixer's gated norm on a Triton kernel, and the two values no serving engine reads the way upstream's
trainer does. Idempotent; a moved upstream signature fails loud. The composite's head accessors, which change no
forward, are set at import."""

import functools
import logging
from types import ModuleType

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn

from halo.kernels.gated_group_norm import gated_group_rms_norm
from halo.kernels.ssd_edges import DTYPES as _KERNEL_DTYPES  # the scan ends' and the gated norm's
from halo.kernels.ssd_edges import scan_in
from halo.kernels.ssd_inter import ssd_inter
from halo.kernels.ssd_intra import cumulative_decay, ssd_intra
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.row_documents import row_documents
from halo.models.unread_projection import unread_projections
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def _resolve_row_layout(seq_idx: torch.Tensor) -> tuple[int, ...]:
    """Every document's length, in row-major order."""
    batch, length = seq_idx.shape
    return tuple(
        document.stop - document.start for document in row_documents(seq_idx, None, batch, length, seq_idx.device)
    )


@functools.lru_cache(maxsize=8)
def _chunk_aligned(lengths: tuple[int, ...], chunk: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Every document from a chunk boundary, padded to the next: the source token of each aligned position, each token's
    aligned position, and each chunk's document. A pad repeats its document's last token: it sits past every token of
    that document, so only dropped outputs and the state its next document resets read it, and its gradient is zero."""
    gather: list[int] = []
    scatter: list[int] = []
    owner: list[int] = []
    start = 0
    for document, length in enumerate(lengths):
        chunks = -(-length // chunk)
        scatter += range(len(gather), len(gather) + length)
        gather += [*range(start, start + length), *[start + length - 1] * (chunks * chunk - length)]
        owner += [document] * chunks
        start += length
    # A later training step reuses them, and autograd saves no inference tensor.
    with torch.inference_mode(False):
        return tuple(torch.tensor(index, dtype=torch.long, device=device) for index in (gather, scatter, owner))


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _intra_kernel_fits(x: torch.Tensor, heads_per_group: int) -> bool:
    """The intra-chunk kernel (:mod:`halo.kernels.ssd_intra`) on CUDA, for chunks of whole 32-row blocks, a
    power-of-two head_dim of at least 16 (``tl.dot``'s smallest operand) and a power-of-two number of heads per group;
    the einsum chain otherwise."""
    chunk, head_dim = x.shape[2], x.shape[4]
    powers_of_two = head_dim & (head_dim - 1) == 0 and heads_per_group & (heads_per_group - 1) == 0
    return x.is_cuda and chunk % 32 == 0 and head_dim >= 16 and powers_of_two


def _inter_kernel_fits(x: torch.Tensor, state_size: int) -> bool:
    """The inter-chunk kernels (:mod:`halo.kernels.ssd_inter`) past the intra-chunk ones, for chunks and a state of
    whole 64-wide slices, a power-of-two state, and a state per head of whole 1024-element blocks; the einsum chain
    otherwise."""
    chunk, head_dim = x.shape[2], x.shape[4]
    power_of_two = state_size & (state_size - 1) == 0
    return chunk % 64 == 0 and state_size >= 64 and power_of_two and (head_dim * state_size) % 1024 == 0


# Below this many tokens the eager ends are faster on an H200: four launches cost more than the memory they save.
_EDGE_MIN_TOKENS = 4096


def _edge_kernels_fit(hidden_states, D, chunk_size, state_size, groups, plain: bool) -> bool:
    """The kernels of the scan's two ends (:mod:`halo.kernels.ssd_edges`), where the scan's own all run: whole chunks,
    a ``D`` per head, no state to take or to give a gradient."""
    batch, length, heads, head_dim = hidden_states.shape
    if not plain or length % chunk_size or D.shape != (heads,) or hidden_states.dtype not in _KERNEL_DTYPES:
        return False
    if batch * length < _EDGE_MIN_TOKENS:
        return False
    chunked = hidden_states.reshape(batch, -1, chunk_size, heads, head_dim)
    return _intra_kernel_fits(chunked, heads // groups) and _inter_kernel_fits(chunked, state_size)


# Only a small reentrant scan retains the read-out and entering states across the checkpoint boundary. With one
# Lightning microbatch in flight this costs 5.80 GiB across 23 mixers at 8k x 1, and zero at the long-context peak.
_READOUT_CACHE_BYTES = 272 * 2**20


def _joint_scan_fits(x, groups, state):
    """The group-folded IEEE bmm + diagonal kernel layout measured on Hopper. No change to a TF32-enabled matmul."""
    return (
        (*x.shape[2:], groups, state) == (128, 64, 64, 8, 128)
        and torch.get_float32_matmul_precision() == "highest"
        and torch.cuda.get_device_capability(x.device)[0] == 9
    )


def _passed_states(states: torch.Tensor, decays: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
    """The state entering each chunk and the one past the last, from each chunk's own state and total log decay."""
    decay_chunk = nemotron_modeling.segment_sum(F.pad(decays, (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    return torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)


def _grouped_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    chunk_owner=None,
    state_grad=False,
):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. With ``chunk_owner``, each chunk's document in a row of one, no state crosses
    from one document to the next. Returns the output and the state past the last chunk, which the kernels give no
    gradient: with ``state_grad`` the eager passing runs."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    pad_size = (chunk_size - length % chunk_size) % chunk_size
    plain = initial_states is None and not state_grad
    edges = _edge_kernels_fit(hidden_states, D, chunk_size, state_size, groups, plain)
    if edges:
        scan_input, residual = scan_in(hidden_states, dt, D)
    else:
        hidden_states = hidden_states.float()
        # Upstream's pad copies even when there is nothing to pad, as for a whole chunk-sized row or aligned documents.
        padded = nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size) if pad_size else hidden_states
        residual = D[..., None] * padded
        scan_input = hidden_states * dt[..., None]

    def in_chunks(tensor):
        if pad_size:
            return nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        return tensor.reshape(batch, -1, chunk_size, *tensor.shape[2:])

    x, A = in_chunks(scan_input), in_chunks(A.float() * dt)
    del scan_input
    chunks = x.shape[1]
    kernels = _intra_kernel_fits(x, heads_per_group)
    fits = kernels and initial_states is None and _inter_kernel_fits(x, state_size)
    fused = fits and not state_grad
    if edges and not fused:
        raise RuntimeError("The scan's edge kernels ran without its own: the residual holds no value.")
    acum = cumulative_decay(A) if kernels else None
    gram = replay = None
    if fused and _joint_scan_fits(x, groups, state_size):
        # Convert the conv's slices straight into the layout of the three cuBLAS projections, rather than casting
        # and then copying them for every contraction. The state and group reductions read this same layout.
        B, C = (
            in_chunks(t).transpose(2, 3).to(dtype=torch.float32, memory_format=torch.contiguous_format) for t in (B, C)
        )
        gram = torch.matmul(C, B.transpose(-1, -2))
        y_diag = None
        cache_bytes = x.nbytes + batch * (chunks + 1) * heads * head_dim * state_size * 4
        scope = active_recompute_scope()
        if scope is not None and cache_bytes <= _READOUT_CACHE_BYTES:
            replay = scope.reentrant_replay_slot(_grouped_chunk_scan, "readout")
    else:
        B, C = in_chunks(B.float()), in_chunks(C.float())
        y_diag = ssd_intra(x, A, acum, B, C) if kernels else None
    if fused:
        skip = (residual, hidden_states, D) if edges else None
        y, final_state = ssd_inter(x, A, acum, B, C, y_diag, chunk_owner, skip, replay, gram)
        output = y.reshape(batch, -1, heads, head_dim)
        if not edges:
            output = output + residual
        return (output[:, :length] if pad_size > 0 else output), final_state
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    if y_diag is None:
        L = torch.exp(nemotron_modeling.segment_sum(A))
        G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
        M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
        del G, L
        y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
        del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decays = A_cumsum[:, :, :, -1]
    if chunk_owner is None:
        passed = _passed_states(states, decays, previous)
        states, final_state = passed[:, :-1], passed[:, -1]
    else:
        # Each document alone, as a product with a zero decay lets an infinite state cross.
        counts = torch.bincount(chunk_owner).tolist()
        pieces = zip(states.split(counts, dim=1), decays.split(counts, dim=2), strict=True)
        passed = [_passed_states(piece, decay, previous) for piece, decay in pieces]
        states = torch.cat([piece[:, :-1] for piece in passed], dim=1)
        final_state = passed[-1][:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


def _scan_documents(
    lengths: tuple[int, ...], hidden_states, dt, A, B, C, chunk_size, **scan_arguments
) -> torch.Tensor:
    """Every document of the batch in one scan, each from a chunk boundary and a zero state."""
    gather, scatter, owner = _chunk_aligned(lengths, chunk_size, hidden_states.device)

    # index_select over advanced indexing: its backward is an index_add, not a sort of the indices.
    def aligned(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(-1, *tensor.shape[2:]).index_select(0, gather)[None]

    hidden_states_, dt_, B_, C_ = (aligned(tensor) for tensor in (hidden_states, dt, B, C))
    scanned, _ = _grouped_chunk_scan(
        hidden_states_, dt_, A, B_, C_, chunk_size=chunk_size, chunk_owner=owner, **scan_arguments
    )
    return scanned[0].index_select(0, scatter).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        lengths = None if seq_idx is None else _row_layout(seq_idx)
        if lengths is not None and len(lengths) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(lengths, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        output, final_state = _grouped_chunk_scan(
            hidden_states,
            dt,
            A,
            B,
            C,
            initial_states=initial_states,
            state_grad=return_final_states and torch.is_grad_enabled(),
            **scan_arguments,
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)
        # The mixer casts its norm's output to its own dtype right after, so that norm may store it there.
        self.norm.output_cast_by_mixer = True

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_gated_norm() -> None:
    """The mixer's gated norm in one Triton pass forward and one backward: eager runs eight fp32 ops over the
    ``[tokens, intermediate]`` output of the scan per Mamba layer, and runs them again under recompute. Off CUDA,
    ungated, in fp64 or with a gate of another shape, upstream's."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if (
            gate is None
            or not hidden_states.is_cuda
            or hidden_states.dtype not in _KERNEL_DTYPES
            or gate.shape != hidden_states.shape
        ):
            return original_forward(self, hidden_states, gate)
        # A mixer's own norm, without autocast: the gate is in the mixer's input dtype, which the mixer casts this output
        # to right after, so from an fp32 scan output the kernel stores it there, the one rounding that cast makes. Any
        # other caller gets upstream's dtype.
        owned = getattr(self, "output_cast_by_mixer", False)
        stored = owned and hidden_states.dtype == torch.float32 and gate.dtype in _KERNEL_DTYPES
        out_dtype = gate.dtype if stored and not torch.is_autocast_enabled("cuda") else None
        weight, eps = self.weight, self.variance_epsilon
        return gated_group_rms_norm(hidden_states, gate, weight, self.group_size, eps, out_dtype)

    patch_layer_forward(norm_cls, forward)


def _last_projections(mixer: nn.Module) -> tuple[tuple[nn.Module | None, ...], ...]:
    """The path to every projection that feeds the block's output alone: a Mamba, attention or MoE mixer's, EP-wrapped
    or not."""
    shared = getattr(mixer, "shared_experts", None)
    return (
        (mixer, getattr(mixer, "out_proj", None)),
        (mixer, getattr(mixer, "o_proj", None)),
        (mixer, shared, getattr(shared, "down_proj", None)),
        (mixer, getattr(mixer, "fc2_latent_proj", None)),
    )


def _patch_block() -> None:
    block_cls = nemotron_modeling.NemotronHBlock
    original_forward = block_cls.forward

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        with unread_projections(self, _last_projections(self.mixer)):
            return original_forward(self, *args, **kwargs)

    patch_layer_forward(block_cls, forward)


def _mixer_layouts(model: nn.Module) -> set[tuple]:
    """What decides the kernels a CUDA Mamba mixer of ``model`` compiles: its device, the gate's dtype (its conv's,
    which never takes an adapter), the norm weight's dtype, and its shape."""
    return {
        (
            mixer.conv1d.weight.device,
            mixer.conv1d.weight.dtype,
            mixer.norm.weight.dtype,
            mixer.num_heads,
            mixer.head_dim,
            mixer.n_groups,
            mixer.ssm_state_size,
            mixer.chunk_size,
            mixer.norm.group_size,
            mixer.norm.variance_epsilon,
        )
        for mixer in model.modules()
        if isinstance(mixer, nemotron_modeling.NemotronHMamba2Mixer) and mixer.conv1d.weight.device.type == "cuda"
    }


def _warm_mixer_kernels(
    device, gate_dtype, norm_dtype, heads, head_dim, groups, state, chunk, norm_group, eps
) -> None:
    # Two chunks of zeros, forward and backward: the intra-chunk kernels, the inter-chunk ones on a whole row and on
    # two documents, and the gated norm on the fp32 scan output. Zeros draw nothing from the RNG.
    def leaf(*shape, dtype=torch.float32):
        return torch.zeros(*shape, device=device, dtype=dtype, requires_grad=True)

    x, a = leaf(1, 2, chunk, heads, head_dim), leaf(1, 2, chunk, heads)
    B, C = leaf(1, 2, chunk, groups, state), leaf(1, 2, chunk, groups, state)
    outputs = []
    intra = _intra_kernel_fits(x, heads // groups)
    inter = intra and _inter_kernel_fits(x, state)
    if not inter and is_global_main_process():
        logger.warning(
            "Nemotron-H's Mamba scan runs on the einsum chain %s, slower than its Triton kernels, which do not take "
            "chunk_size %d, head_dim %d, %d heads per group and state_size %d.",
            "between chunks" if intra else "whole",
            chunk,
            head_dim,
            heads // groups,
            state,
        )
    if intra:
        acum = cumulative_decay(a)
        outputs.append(ssd_intra(x, a, acum, B, C))
        if inter:
            owner = torch.arange(2, device=device)
            outputs += [ssd_inter(x, a, acum, B, C, outputs[0], chunk_owner)[0] for chunk_owner in (None, owner)]
    joint = inter and _joint_scan_fits(x, groups, state)
    if joint:
        Bg, Cg = B.transpose(2, 3).contiguous(), C.transpose(2, 3).contiguous()
        gram = torch.matmul(Cg, Bg.transpose(-1, -2))
        outputs.append(ssd_inter(x, a, acum, Bg, Cg, None, gram=gram)[0])
    if inter and gate_dtype in _KERNEL_DTYPES:  # the scan's two ends, on the conv's dtype
        hidden, dt = leaf(1, 2 * chunk, heads, head_dim, dtype=gate_dtype), leaf(1, 2 * chunk, heads)
        scan_input, residual = scan_in(hidden, dt, leaf(heads))
        skip = (residual, hidden, leaf(heads))
        outputs.append(ssd_inter(scan_input.view(x.shape), a, acum, B, C, outputs[0], None, skip)[0])
        if joint:
            outputs.append(ssd_inter(scan_input.view(x.shape), a, acum, Bg, Cg, None, skip=skip, gram=gram)[0])
    if gate_dtype in _KERNEL_DTYPES:
        features = heads * head_dim
        scan_output, gate = leaf(2 * chunk, features), leaf(2 * chunk, features, dtype=gate_dtype)
        for out_dtype in (None, gate_dtype):  # under autocast, and without
            weight = leaf(features, dtype=norm_dtype)
            outputs.append(gated_group_rms_norm(scan_output, gate, weight, norm_group, eps, out_dtype))
    if outputs:
        torch.autograd.backward([output.float().sum() for output in outputs])
    torch.cuda.synchronize(device)


def warm_nemotron_h_kernels(model: nn.Module) -> None:
    """Compile the scan and gated norm kernels each CUDA Mamba mixer of ``model`` runs, on a whole row and on
    documents, so no step compiles one, and warn of a mixer whose shape the scan's refuse. Rank-local, no collective."""
    if not torch.cuda.is_available():
        return
    with torch.autocast("cuda", enabled=False):
        for layout in sorted(_mixer_layouts(model), key=str):
            _warm_mixer_kernels(*layout)


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(
        nemotron_modeling.NemotronHRMSNormGated.forward, ("self", "hidden_states", "gate"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_gated_norm()
    _patch_block()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    register_kernel_warmup(warm_nemotron_h_kernels)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, its gated norm onto a "
            "Triton kernel, Radio's lambda1, and PEFT's Mamba target check to admit out_proj"
        )
