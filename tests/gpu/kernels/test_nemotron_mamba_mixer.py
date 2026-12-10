#!/usr/bin/env python
"""Nemotron-H's Mamba block at the release's shape on the CUDA conv kernel, whose packed path and recompute only run
here: the load's warm-up leaves no kernel to compile, documents equal themselves alone, each GC mode equals no GC, the
grouped body and the gated norm kernel equal upstream's, and the recompute stays under its per-token memory bar."""

import copy
import functools
import statistics
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import NemotronHConfig
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.kernels import gated_group_norm, ssd_edges, ssd_inter, ssd_intra
from halo.models.families import nemotron_h
from halo.models.families.nemotron_h import apply_nemotron_h_patches, warm_nemotron_h_kernels
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import NEMOTRON_H_RELEASE_TEXT_CONFIG
from tests.common.nemotron_h import nemotron_h_lightning_config
from tests.common.numerics import fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

_LAYER = 0
_SEED = 1234
_DOCUMENTS = {
    "even": (512,) * 16,
    "skewed": (4096, 2048, 1024, 512, 256, 128, 64, 64),
    "short": (128,) * 64,
}
_ROW_TOKENS = 8192
_LONG_ROW_TOKENS = 32768
# Stock init hides a crossed boundary below rounding.
_IN_PROJ_SCALE = 50.0
# bf16 at the block's output, a document against itself alone.
_ISOLATED = 2e-2
_CROSSED = 1e-1
_FP32_SCAN = 1e-5
# A chunk and one token, and both sides of a chunk.
_EDGE_DOCUMENTS = (1, 127, 128, 129, 257)
# The norm kernel against upstream's fp32 body: summation order only, then the bf16 rounding of the gate's and the
# weight's gradients.
_FP32_NORM = 1e-6
_BF16_NORM_GRAD = 1e-3
# The share of the norm's bf16 outputs that storing in the kernel may move by one step.
_BF16_TIES = 2e-5
_GC_GRAD_REL = 5e-3
# Peak net of the block's gradients, reentrant recompute, with the per-group scan.
_RECOMPUTE_MB_PER_TOKEN = 0.85
_TIMED_PASSES = 5

# The config of the blocks under test: the release's, then Lightning's for the checks that ``run`` repeats.
_config = NEMOTRON_H_RELEASE_TEXT_CONFIG


def _block(device: torch.device) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(_SEED)
    config = NemotronHConfig(**_config)
    config._attn_implementation = "sdpa"
    block = nemotron_modeling.NemotronHBlock(config, layer_idx=_LAYER)
    assert isinstance(block.mixer, nemotron_modeling.NemotronHMamba2Mixer), "the release's layer 0 is Mamba"
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(_IN_PROJ_SCALE)
    return block.to(device=device, dtype=torch.bfloat16).train()


def _hidden(tokens: int, device: torch.device) -> torch.Tensor:
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden_size = _config["hidden_size"]
    return torch.randn(1, tokens, hidden_size, generator=generator, device=device, dtype=torch.bfloat16)


def _seq_idx(lengths: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return (
        torch.cat([torch.full((length,), index, device=device) for index, length in enumerate(lengths)])
        .int()
        .unsqueeze(0)
    )


def _spans(lengths: tuple[int, ...]) -> list[tuple[int, int]]:
    edges = torch.tensor([0, *lengths]).cumsum(0).tolist()
    return list(zip(edges[:-1], edges[1:], strict=True))


def _graph_names(output: torch.Tensor) -> set[str]:
    seen, stack, names = set(), [output.grad_fn], set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        names.add(type(node).__name__)
        stack.extend(next_node for next_node, _ in node.next_functions)
    return names


def _compiled_variants() -> int:
    """Every variant the scan and norm kernels have compiled or loaded in this process."""
    kernels = [
        kernel
        for module in (ssd_intra, ssd_inter, ssd_edges, gated_group_norm)
        for kernel in vars(module).values()
        if hasattr(kernel, "device_caches")
    ]
    return sum(len(cache[0]) for kernel in kernels for cache in kernel.device_caches.values())


def test_the_warm_up_leaves_no_kernel_to_compile(device: torch.device) -> None:
    """Runs first, on kernels nothing has launched: past the load's warm-up, a whole row and documents at another
    length compile nothing, as a first compile mid-run stalls every peer in the next collective."""
    block = _block(device)
    warm_nemotron_h_kernels(block)
    warm = _compiled_variants()
    assert warm > 0, "the warm-up compiled nothing"
    for lengths in (None, _DOCUMENTS["skewed"], (1000, 3000)):
        tokens = _ROW_TOKENS if lengths is None else sum(lengths)
        kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
        _loss_and_grads(block, _hidden(tokens, device).requires_grad_(True), None, **kwargs)
    log(f"  {warm} variants after the warm-up, {_compiled_variants()} after the steps")
    assert _compiled_variants() == warm, f"{_compiled_variants() - warm} variants compiled past the warm-up"


def test_the_conv_kernel_runs(device: torch.device) -> None:
    """The stack's proof of what it measured: the graph holds the kernel's backward, not a cuDNN convolution."""
    block = _block(device)
    names = _graph_names(block(_hidden(2048, device)))
    assert any("CausalConv1d" in name for name in names), sorted(names)
    assert not any(name.startswith("Convolution") for name in names), sorted(names)


def test_a_document_equals_itself_alone(device: torch.device, lengths: tuple[int, ...]) -> None:
    block = _block(device)
    hidden = _hidden(sum(lengths), device)
    with torch.no_grad():
        row = block(hidden, seq_idx=_seq_idx(lengths, device)).float()
        whole = block(hidden).float()
        alone = torch.cat([block(hidden[:, start:stop]).float() for start, stop in _spans(lengths)], dim=1)
    isolated, crossed = max_abs_rel_err(row, alone), max_abs_rel_err(whole, alone)
    log(f"  {len(lengths)} documents: isolated {isolated:.2e}, whole-row control {crossed:.2e}")
    assert isolated <= _ISOLATED, f"a document moved by {isolated}"
    assert crossed >= _CROSSED, f"the whole row moved only {crossed}, so the row tests nothing"


def test_upstreams_scan_refuses_the_marker(device: torch.device, stock_scan, stock_fused) -> None:
    """Upstream's dispatch raises on ``seq_idx`` without ``mamba-ssm``, so a packed row needs both replacements."""
    nemotron_modeling.mamba2_chunk_scan, patched_scan = stock_scan, nemotron_modeling.mamba2_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined, patched_fused = (
        stock_fused,
        nemotron_modeling.mamba2_split_conv1d_scan_combined,
    )
    lengths = _DOCUMENTS["even"]
    try:
        block = _block(device)
        try:
            with torch.no_grad():
                block(_hidden(sum(lengths), device), seq_idx=_seq_idx(lengths, device))
        except ValueError as error:
            assert "keep packed sequences apart" in str(error), error
        else:
            raise AssertionError("upstream took a packed row, so its dispatch no longer refuses and the pin is moot")
    finally:
        nemotron_modeling.mamba2_chunk_scan = patched_scan
        nemotron_modeling.mamba2_split_conv1d_scan_combined = patched_fused


def _upstreams_scan_at_fp64(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit, **_kwargs):
    """Upstream's ``mamba2_chunk_scan`` without its casts to fp32: the reference both scans are measured against."""
    batch, length, heads, _ = hidden_states.shape
    dt = dt + dt_bias
    dt = torch.clamp(F.softplus(dt) if dt_softplus else dt, min=dt_limit[0], max=dt_limit[1])
    B, C = (tensor.repeat_interleave(heads // B.shape[2], dim=2) for tensor in (B, C))
    pad = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad)
    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad, chunk_size)
        for tensor in (hidden_states * dt[..., None], A * dt, B, C)
    )
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)
    M = torch.einsum("bclhn,bcshn->bclsh", C, B) * torch.exp(nemotron_modeling.segment_sum(A)).permute(0, 2, 3, 4, 1)
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    states = torch.einsum("bclhn,bclhp->bchpn", B * decay, x)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    decay_chunk = torch.exp(nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))).transpose(1, 3)
    states = torch.einsum("bzch,bzhpn->bchpn", decay_chunk, states)[:, :-1]
    y_off = torch.einsum("bclhn,bchpn->bclhp", C, states) * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    output = (y_diag + y_off).reshape(batch, -1, heads, x.shape[-1]) + residual
    return output[:, :length]


def test_the_grouped_body_equals_upstreams(device: torch.device, stock_scan) -> None:
    """On the kernel's fp32 path, where the CPU suite cannot reach a GEMM: output and gradients, against upstream's
    math at fp64. The block's random weights take a chunk's cumulative decay to -2.6e5, where an fp32 cumulative sum
    resolves 0.03; upstream's fp32 scan sums it in fp32, the kernels in fp64. So each scan is held to the larger of
    the fp32 floor and 1.5x upstream's own error."""
    block = _block(device)
    captured: dict[str, torch.Tensor] = {}
    scan = nemotron_modeling.mamba2_chunk_scan

    def capture(hidden_states, dt, A, B, C, **kwargs):
        captured.update(hidden_states=hidden_states.detach(), dt=dt.detach(), B=B.detach(), C=C.detach())
        captured.update(arguments=(A.detach(), kwargs))
        return scan(hidden_states, dt, A, B, C, **kwargs)

    nemotron_modeling.mamba2_chunk_scan = capture
    try:
        with torch.no_grad():
            block(_hidden(_ROW_TOKENS, device))
    finally:
        nemotron_modeling.mamba2_chunk_scan = scan
    A, kwargs = captured.pop("arguments")
    results = []
    for function, dtype in (
        (stock_scan, torch.float32),
        (nemotron_h._document_chunk_scan, torch.float32),
        (_upstreams_scan_at_fp64, torch.float64),
    ):
        # A leaf's stored gradient keeps what the body computed.
        inputs = {key: value.to(dtype).requires_grad_(True) for key, value in captured.items()}
        arguments = {key: value.to(dtype) if torch.is_tensor(value) else value for key, value in kwargs.items()}
        output = function(**inputs, A=A.to(dtype), **arguments)
        output.to(dtype).pow(2).sum().backward()
        results.append((output.detach(), {key: value.grad for key, value in inputs.items()}))
    (upstream, upstream_grads), (ours, grads), (reference, reference_grads) = results
    bar = max(_FP32_SCAN, 1.5 * max_abs_rel_err(upstream, reference))
    assert max_abs_rel_err(ours, reference) <= bar
    for key, reference_grad in reference_grads.items():
        bar = max(_FP32_SCAN, 1.5 * fro_rel_err(upstream_grads[key], reference_grad))
        assert fro_rel_err(grads[key], reference_grad) <= bar, key


def _scan_inputs(block, batch: int, tokens: int, device: torch.device) -> tuple[dict, dict]:
    """Random inputs of the block's scan in fp32, every one a leaf, and its other arguments. The decay is mild, so a
    state crosses a chunk."""
    mixer = block.mixer
    generator = torch.Generator(device=device).manual_seed(_SEED)

    def rand(*shape):
        return torch.randn(*shape, generator=generator, device=device)

    heads, groups, state = mixer.num_heads, mixer.n_groups, mixer.ssm_state_size
    inputs = {
        "hidden_states": rand(batch, tokens, heads, mixer.head_dim),
        "dt": rand(batch, tokens, heads) - 4.0,
        "A": -rand(heads).abs() - 0.5,
        "B": rand(batch, tokens, groups, state) * 0.3,
        "C": rand(batch, tokens, groups, state) * 0.3,
        "D": rand(heads),
        "dt_bias": rand(heads) * 0.1,
    }
    arguments = {"chunk_size": mixer.chunk_size, "initial_states": None, "dt_softplus": True}
    arguments |= {"dt_limit": (0.0, float("inf")), "return_final_states": False}
    return {key: value.requires_grad_(True) for key, value in inputs.items()}, arguments


def _leaves(inputs: dict, dtype: torch.dtype = torch.float32, rows: slice | None = None) -> dict:
    """Fresh leaves of the same values; a tensor of tokens keeps ``rows`` of them."""
    rows = slice(None) if rows is None else rows
    return {
        key: (value if value.dim() < 2 else value[:, rows]).detach().to(dtype, copy=True).requires_grad_(True)
        for key, value in inputs.items()
    }


def test_the_kernels_equal_upstreams_at_fp64_in_a_batch(device: torch.device) -> None:
    """Rows of several sequences, the last one short of a chunk: output and every input's gradient under a random
    cotangent."""
    inputs, arguments = _scan_inputs(_block(device), 3, 300, device)
    cotangent = torch.randn(
        3,
        300,
        *inputs["hidden_states"].shape[2:],
        generator=torch.Generator(device=device).manual_seed(1),
        device=device,
    )
    ours_inputs, reference_inputs = _leaves(inputs), _leaves(inputs, torch.float64)
    ours = nemotron_h._document_chunk_scan(**ours_inputs, **arguments)
    reference = _upstreams_scan_at_fp64(**reference_inputs, **arguments)
    (ours * cotangent).sum().backward()
    (reference * cotangent.double()).sum().backward()
    assert "_SSDInterBackward" in _graph_names(ours)
    assert fro_rel_err(ours, reference) <= _FP32_SCAN
    for key, value in reference_inputs.items():
        assert fro_rel_err(ours_inputs[key].grad, value.grad) <= _FP32_SCAN, key


def test_the_intra_kernel_steps_over_a_one_chunk_batch(device: torch.device) -> None:
    """Two rows of one chunk each, whose chunk dim has stride 0: still contiguous, so the kernel reads them as they
    are, and the output and gradients must equal those of the same rows with the usual strides, bit for bit."""
    generator = torch.Generator(device=device).manual_seed(2)
    batch, length, heads, groups, head_dim, state = 2, 128, 8, 2, 64, 32

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=generator, device=device)

    x, dy = rand(batch, length, heads, head_dim), rand(batch, length, heads, head_dim)
    a = -rand(batch, 1, length, heads).abs() * 0.1
    B, C = rand(batch, 1, length, groups, state), rand(batch, 1, length, groups, state)
    shape, flat = (batch, 1, length, heads, head_dim), (length * heads * head_dim, 0, heads * head_dim, head_dim, 1)
    results = []
    for strided in (False, True):
        leaves = [t.clone().requires_grad_(True) for t in (x, a, B, C)]
        rows = leaves[0].as_strided(shape, flat) if strided else leaves[0].reshape(shape)
        cotangent = dy.as_strided(shape, flat) if strided else dy.reshape(shape)
        assert rows.is_contiguous() and cotangent.is_contiguous()
        out = ssd_intra.ssd_intra(rows, leaves[1], ssd_intra.cumulative_decay(leaves[1]), leaves[2], leaves[3])
        results.append([out.reshape(-1), *torch.autograd.grad(out, leaves, cotangent)])
    for usual, strided in zip(*results, strict=True):
        assert torch.equal(usual, strided)


def test_the_edge_kernels_equal_the_eager_ends(device: torch.device) -> None:
    """The scan's input, its output and their gradients against the eager fp32 ops they replace, on a bf16 slice read
    through its stride, the output's ``D * hidden`` added by the inter-chunk read-out: bit for bit, but for the order of
    the sum over a head in dt's gradient. At the config's mixer shape, through the per-head read-out and, where the
    group projection fits, through the joint one."""
    generator = torch.Generator(device=device).manual_seed(_SEED)
    heads, head_dim = _config["mamba_num_heads"], _config["mamba_head_dim"]
    groups, state, chunk = _config["n_groups"], _config["ssm_state_size"], _config["chunk_size"]
    tokens = 8 * chunk
    wide = torch.randn(1, tokens, heads * head_dim + 96, generator=generator, device=device, dtype=torch.bfloat16)
    hidden = wide[..., : heads * head_dim].view(1, tokens, heads, head_dim).requires_grad_(True)
    dt = torch.rand(1, tokens, heads, generator=generator, device=device).requires_grad_(True)
    D = torch.randn(heads, generator=generator, device=device, dtype=torch.bfloat16).requires_grad_(True)
    chunks = (1, tokens // chunk, chunk)
    a = -torch.rand(*chunks, heads, generator=generator, device=device) * 0.1
    B, C = (torch.randn(*chunks, groups, state, generator=generator, device=device) for _ in range(2))
    y_diag = torch.randn(*chunks, heads, head_dim, generator=generator, device=device)
    acum = ssd_intra.cumulative_decay(a)
    cotangents = [torch.randn(1, tokens, heads, head_dim, generator=generator, device=device) for _ in range(2)]
    layouts = {"per head": (B, C, y_diag, None)}
    if nemotron_h._joint_scan_fits(y_diag, groups):
        Bg, Cg = (t.transpose(2, 3).contiguous() for t in (B, C))
        layouts["joint"] = (Bg, Cg, None, torch.matmul(Cg, Bg.transpose(-1, -2)))
    log(f"  {heads} heads in {groups} groups, read-outs: {', '.join(layouts)}")

    for layout, (B_, C_, diag, gram) in layouts.items():

        def scan(scan_input, skip=None):
            view = scan_input.view(*chunks, heads, head_dim)
            y, _ = ssd_inter.ssd_inter(view, a, acum, B_, C_, diag, None, skip, gram)
            return y.view(scan_input.shape)

        def eager():
            hidden32 = hidden.float()
            scan_input = hidden32 * dt[..., None]
            return scan_input, scan(scan_input) + D[..., None] * hidden32

        def kernels():
            scan_input, residual = ssd_edges.scan_in(hidden, dt, D)
            return scan_input, scan(scan_input, (residual, hidden, D))

        results = []
        for function in (eager, kernels):
            scan_input, output = function()
            loss = (scan_input * cotangents[0]).sum() + (output * cotangents[1]).sum()
            results.append((scan_input, output, *torch.autograd.grad(loss, (hidden, dt, D))))
        names = ("scan input", "output", "hidden grad", "dt grad", "D grad")
        for name, reference, ours in zip(names, *results, strict=True):
            error, same = fro_rel_err(ours.float(), reference.float()), torch.equal(ours, reference)
            log(f"  {layout}, {name}: {error:.2e} from eager, bit for bit {same}")
            assert ours.dtype == reference.dtype and ours.shape == reference.shape, (layout, name)
            assert same or name in ("dt grad", "D grad") and error <= _FP32_NORM, (layout, name)


def test_a_loss_on_one_document_reaches_no_other(device: torch.device) -> None:
    """The loss read on the first or on the last document: the others' inputs get an exact zero, and its own gets what
    it gets alone. A document whose state overflows leaves the next one finite."""
    inputs, arguments = _scan_inputs(_block(device), 1, sum(_EDGE_DOCUMENTS), device)
    seq_idx = _seq_idx(_EDGE_DOCUMENTS, device)
    for start, stop in (_spans(_EDGE_DOCUMENTS)[0], _spans(_EDGE_DOCUMENTS)[-1]):
        row, alone = _leaves(inputs), _leaves(inputs, rows=slice(start, stop))
        nemotron_h._document_chunk_scan(**row, **arguments, seq_idx=seq_idx)[:, start:stop].pow(2).sum().backward()
        nemotron_h._document_chunk_scan(**alone, **arguments).pow(2).sum().backward()
        for key in ("hidden_states", "dt", "B", "C"):
            others = row[key].grad.clone()
            own = others[:, start:stop].clone()
            others[:, start:stop] = 0
            assert not others.any(), f"{key} of another document"
            assert fro_rel_err(own, alone[key].grad) <= _FP32_SCAN, key
    broken = _leaves(inputs)
    with torch.no_grad():
        first = _spans(_EDGE_DOCUMENTS)[-2]
        broken["hidden_states"][:, first[0] : first[1]] = 2.0**127
        broken["dt"][:, first[0] : first[1]] = 10.0
        output = nemotron_h._document_chunk_scan(**broken, **arguments, seq_idx=seq_idx)
    assert not output[:, first[0] : first[1]].isfinite().all(), "the document did not overflow, so this tests nothing"
    assert output[:, first[1] :].isfinite().all()


def test_the_final_state_keeps_its_gradient(device: torch.device, stock_scan) -> None:
    """A loss on the state past the last chunk reaches the inputs as through upstream's scan."""
    inputs, arguments = _scan_inputs(_block(device), 1, 2 * 128, device)
    arguments["return_final_states"] = True
    results = []
    for function in (stock_scan, nemotron_h._document_chunk_scan):
        leaves = _leaves(inputs)
        function(**leaves, **arguments)[1].pow(2).sum().backward()
        results.append({key: value.grad for key, value in leaves.items() if value.grad is not None})
    upstream, ours = results
    assert upstream.keys() == ours.keys() and "hidden_states" in ours
    for key, value in upstream.items():
        assert fro_rel_err(ours[key], value) <= _FP32_SCAN, key


def test_the_gated_norm_kernel_equals_upstreams(device: torch.device) -> None:
    """The scan's fp32 output, a bf16 gate and weight; output and every gradient against upstream's, and without
    autocast the same output stored in the gate's dtype by a mixer's own norm, in upstream's by any other. The block's
    graph holds the kernel's backward."""
    block = _block(device)
    norm = block.mixer.norm
    tokens, width = _ROW_TOKENS, norm.weight.numel()
    generator = torch.Generator(device=device).manual_seed(_SEED)
    hidden = torch.randn(1, tokens, width, generator=generator, device=device).requires_grad_(True)
    gate = torch.randn(1, tokens, width, generator=generator, device=device, dtype=torch.bfloat16)
    gate.requires_grad_(True)
    grad = torch.randn(1, tokens, width, generator=generator, device=device)
    results = []
    for forward in (type(norm).forward.__wrapped__, type(norm).forward):
        with torch.autocast("cuda", dtype=torch.bfloat16):  # the fp32 output, as upstream's
            output = forward(norm, hidden, gate)
        results.append((output, *torch.autograd.grad(output, (hidden, gate, norm.weight), grad)))
    (upstream, *upstream_grads), (ours, *grads) = results
    assert ours.dtype == upstream.dtype and fro_rel_err(ours, upstream) <= _FP32_NORM
    bounds = (_FP32_NORM, _BF16_NORM_GRAD, _BF16_NORM_GRAD)
    for name, value, reference, bound in zip(("hidden", "gate", "weight"), grads, upstream_grads, bounds, strict=True):
        assert value.dtype == reference.dtype and fro_rel_err(value, reference) <= bound, name
    # Stored in bf16 against the fp32 output cast there: the two variants' sums may part by one fp32 rounding, which
    # moves a value next to a bf16 tie.
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cast = norm(hidden, gate).to(torch.bfloat16)
    stored = norm(hidden, gate)
    moved = int((stored != cast).sum())
    log(f"  bf16 output: {moved} of {cast.numel()} values off the cast one")
    assert stored.dtype == torch.bfloat16 and moved <= _BF16_TIES * cast.numel()
    loose = copy.deepcopy(norm)  # a norm no mixer casts after: upstream's dtype
    del loose.output_cast_by_mixer
    assert loose(hidden, gate).dtype == type(norm).forward.__wrapped__(loose, hidden, gate).dtype == torch.float32
    leaves = (hidden, gate, norm.weight)
    pair = [torch.autograd.grad(output, leaves, grad.bfloat16()) for output in (stored, cast)]
    assert all(fro_rel_err(*values) <= bound for *values, bound in zip(*pair, bounds, strict=True))
    assert "_GatedGroupRMSNormBackward" in _graph_names(block(_hidden(2048, device)))


def _checkpointed(block, use_reentrant: bool | None, scoped: bool = True):
    """The layer's own checkpoint path, as a trainer enables it: under Halo's recompute scopes."""
    block.gradient_checkpointing = use_reentrant is not None
    if use_reentrant is not None:
        run = functools.partial(checkpoint, use_reentrant=use_reentrant)
        block._gradient_checkpointing_func = scoped_checkpoint_func(run) if scoped else run
    return block


def _loss_and_grads(
    block, hidden, use_reentrant: bool | None, scoped: bool = True, **kwargs
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    block.zero_grad(set_to_none=True)
    loss = _checkpointed(block, use_reentrant, scoped)(hidden, **kwargs).float().pow(2).mean()
    loss.backward()
    return loss.detach(), {name: param.grad.clone() for name, param in block.named_parameters()}


def test_every_gc_mode_equals_no_gc(
    device: torch.device, use_reentrant: bool, lengths: tuple[int, ...] | None
) -> None:
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    plain_loss, plain_grads = _loss_and_grads(block, hidden, None, **kwargs)
    loss, grads = _loss_and_grads(block, hidden, use_reentrant, **kwargs)
    assert loss.isfinite() and max_abs_rel_err(loss, plain_loss) <= _GC_GRAD_REL
    for name, plain in plain_grads.items():
        assert fro_rel_err(grads[name], plain) <= _GC_GRAD_REL, name


def test_the_scoped_recompute_changes_no_gradient(device: torch.device, lengths: tuple[int, ...] | None) -> None:
    """Under a scope the recompute skips ``out_proj``'s value, and every gradient is the whole recompute's bit for bit,
    the conv's aside, as its kernel does not repeat its own."""
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    loss, grads = _loss_and_grads(block, hidden, True, **kwargs)
    hidden_grad, hidden.grad = hidden.grad, None
    whole_loss, whole_grads = _loss_and_grads(block, hidden, True, scoped=False, **kwargs)
    assert torch.equal(loss, whole_loss) and torch.equal(hidden_grad, hidden.grad)
    moved = [name for name, grad in grads.items() if not torch.equal(grad, whole_grads[name])]
    assert set(moved) <= {"mixer.conv1d.weight", "mixer.conv1d.bias"}, moved


def test_the_recompute_stays_under_its_bar(device: torch.device, tokens: int) -> None:
    """Fails the fit table this row's bar underwrites: the recompute is the family's peak layer per token."""
    block = _block(device)
    hidden = _hidden(tokens, device).requires_grad_(True)
    grads_bytes = sum(parameter.numel() * parameter.element_size() for parameter in block.parameters())
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    _loss_and_grads(block, hidden, True)
    peak = torch.cuda.max_memory_allocated(device) - base - grads_bytes
    per_token = peak / tokens / 2**20
    log(f"  recompute peak at S={tokens}: {per_token:.3f} MB/token")
    assert per_token <= _RECOMPUTE_MB_PER_TOKEN, f"{per_token} MB/token"


def _head_by_head(check) -> None:
    """The check on the scan that projects head by head: what a GPU or a matmul precision that the group projection
    doesn't take runs."""
    fits = nemotron_h._joint_scan_fits
    nemotron_h._joint_scan_fits = lambda x, groups: False
    try:
        check()
    finally:
        nemotron_h._joint_scan_fits = fits


def _layer_milliseconds(device: torch.device, lengths: tuple[int, ...] | None) -> float:
    """One layer's reentrant forward and backward, median over a few passes after the first."""
    block = _block(device)
    tokens = _ROW_TOKENS if lengths is None else sum(lengths)
    hidden = _hidden(tokens, device).requires_grad_(True)
    kwargs = {} if lengths is None else {"seq_idx": _seq_idx(lengths, device)}
    times = []
    for _ in range(_TIMED_PASSES + 1):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _loss_and_grads(block, hidden, True, **kwargs)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times[1:])


@gpu_test_main(exact_world_size=1, prefix="nemotron_mamba_mixer")
def run(ctx):
    stock_scan = nemotron_modeling.mamba2_chunk_scan
    stock_fused = nemotron_modeling.mamba2_split_conv1d_scan_combined
    apply_nemotron_h_patches()
    device = ctx.device
    checks: dict[str, bool] = {}
    record_check(
        checks, "the_warm_up_leaves_no_kernel_to_compile", lambda: test_the_warm_up_leaves_no_kernel_to_compile(device)
    )
    record_check(checks, "the_conv_kernel_runs", lambda: test_the_conv_kernel_runs(device))
    for name, lengths in _DOCUMENTS.items():
        record_check(
            checks,
            f"a_document_equals_itself_alone[{name}]",
            functools.partial(test_a_document_equals_itself_alone, device, lengths),
        )
    record_check(
        checks,
        "upstreams_scan_refuses_the_marker",
        lambda: test_upstreams_scan_refuses_the_marker(device, stock_scan, stock_fused),
    )
    record_check(
        checks, "the_grouped_body_equals_upstreams", lambda: test_the_grouped_body_equals_upstreams(device, stock_scan)
    )
    record_check(
        checks,
        "the_kernels_equal_upstreams_at_fp64_in_a_batch",
        lambda: test_the_kernels_equal_upstreams_at_fp64_in_a_batch(device),
    )
    record_check(
        checks,
        "the_intra_kernel_steps_over_a_one_chunk_batch",
        lambda: test_the_intra_kernel_steps_over_a_one_chunk_batch(device),
    )
    record_check(
        checks, "the_edge_kernels_equal_the_eager_ends", lambda: test_the_edge_kernels_equal_the_eager_ends(device)
    )
    record_check(
        checks,
        "a_loss_on_one_document_reaches_no_other",
        lambda: test_a_loss_on_one_document_reaches_no_other(device),
    )
    record_check(
        checks,
        "the_final_state_keeps_its_gradient",
        lambda: test_the_final_state_keeps_its_gradient(device, stock_scan),
    )
    record_check(
        checks, "the_gated_norm_kernel_equals_upstreams", lambda: test_the_gated_norm_kernel_equals_upstreams(device)
    )
    for use_reentrant in (True, False):
        for name, lengths in (("whole_row", None), ("documents", _DOCUMENTS["even"])):
            record_check(
                checks,
                f"every_gc_mode_equals_no_gc[reentrant={use_reentrant}-{name}]",
                functools.partial(test_every_gc_mode_equals_no_gc, device, use_reentrant, lengths),
            )
    for name, lengths in (("whole_row", None), *_DOCUMENTS.items()):
        record_check(
            checks,
            f"the_scoped_recompute_changes_no_gradient[{name}]",
            functools.partial(test_the_scoped_recompute_changes_no_gradient, device, lengths),
        )
    for tokens in (_ROW_TOKENS, _LONG_ROW_TOKENS):
        record_check(
            checks,
            f"the_recompute_stays_under_its_bar[{tokens}]",
            functools.partial(test_the_recompute_stays_under_its_bar, device, tokens),
        )
    # Both shapes take the group projection on Hopper, so the head-by-head scan gets its own checks.
    record_check(
        checks,
        "the_kernels_equal_upstreams_at_fp64_in_a_batch[head-by-head]",
        functools.partial(
            _head_by_head, functools.partial(test_the_kernels_equal_upstreams_at_fp64_in_a_batch, device)
        ),
    )
    record_check(
        checks,
        "a_loss_on_one_document_reaches_no_other[head-by-head]",
        functools.partial(_head_by_head, functools.partial(test_a_loss_on_one_document_reaches_no_other, device)),
    )
    metrics = {"layer_ms[whole_row]": _layer_milliseconds(device, None)}
    metrics.update({f"layer_ms[{name}]": _layer_milliseconds(device, lengths) for name, lengths in _DOCUMENTS.items()})
    # The same checks at Lightning's shape, 64 heads in 8 groups where the release has 128.
    global _config
    _config = nemotron_h_lightning_config()
    record_check(
        checks,
        "the_warm_up_leaves_no_kernel_to_compile[lightning]",
        functools.partial(test_the_warm_up_leaves_no_kernel_to_compile, device),
    )
    record_check(
        checks,
        "the_kernels_equal_upstreams_at_fp64_in_a_batch[lightning]",
        functools.partial(test_the_kernels_equal_upstreams_at_fp64_in_a_batch, device),
    )
    record_check(
        checks,
        "the_edge_kernels_equal_the_eager_ends[lightning]",
        functools.partial(test_the_edge_kernels_equal_the_eager_ends, device),
    )
    record_check(
        checks,
        "a_loss_on_one_document_reaches_no_other[lightning]",
        functools.partial(test_a_loss_on_one_document_reaches_no_other, device),
    )
    record_check(
        checks,
        "the_final_state_keeps_its_gradient[lightning]",
        lambda: test_the_final_state_keeps_its_gradient(device, stock_scan),
    )
    for use_reentrant in (True, False):
        record_check(
            checks,
            f"every_gc_mode_equals_no_gc[lightning-reentrant={use_reentrant}]",
            functools.partial(test_every_gc_mode_equals_no_gc, device, use_reentrant, None),
        )
    for name, lengths in (("whole_row", None), ("even", _DOCUMENTS["even"])):
        record_check(
            checks,
            f"the_scoped_recompute_changes_no_gradient[lightning-{name}]",
            functools.partial(test_the_scoped_recompute_changes_no_gradient, device, lengths),
        )
    return {"checks": checks, "metrics": metrics}


if __name__ == "__main__":
    run()
