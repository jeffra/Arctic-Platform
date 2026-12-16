# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU transport parity, router replay and checkpoint tests for native EP."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.checkpoint import checkpoint

from arctic_platform.model.implementations.moe.distributed.ep_backend import get_ep_comm_module
from arctic_platform.model.implementations.moe.distributed.ep_backend import uses_dispatch_ep


def _run(backend, x, ids, scores, weights, before, **kwargs):
    ep = get_ep_comm_module(backend)
    x, scores, weights = (v.clone().requires_grad_() for v in (x, scores, weights))
    pending = ep.dispatch_tokens_async(
        x, ids, scores, 288, dist.group.WORLD, score_before_experts=before, **kwargs
    )
    assert pending.hidden_states.dtype == pending.scores.dtype == torch.float32
    rows, counts, state = ep.finalize_dispatch_tokens(pending)
    assert rows.dtype == x.dtype
    scales = weights.repeat_interleave(counts).unsqueeze(1)
    result = rows * scales if rows.size(0) else rows.detach()
    y = ep.combine_tokens(result, state)
    y.float().square().sum().backward()
    return y.detach(), counts, x.grad, scores.grad, weights.grad


def _worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(17 + rank)
        # GLM top-8 with multiple experts per owner, padding and uneven splits.
        ids = torch.tensor([[0, 1, 9, 143, 144, 145, 222, 287], [4, 5, 6, 7, 8, 9, 10, -1]])[: 2 - rank]
        scores = torch.rand(ids.shape)
        scores[0, 2] = 0
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(len(ids), 16, dtype=dtype)
            weights = torch.randn(144, dtype=dtype)
            for routes in (ids, ids.masked_fill(ids >= 144, -1)):
                for before in (True, False):
                    args = (x, routes, scores, weights, before)
                    reference = _run("nccl", *args)
                    actual = _run("torch_native", *args)
                    assert actual[2] is not None and actual[3] is not None
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    mixed = _run("torch_native", *args, precision="mixed")
                    torch.testing.assert_close(mixed, reference, rtol=0, atol=0)
                    reduced = _run("torch_native", *args, precision="bf16")
                    torch.testing.assert_close(reduced[1], reference[1])
                    for value in reduced:
                        if value is not None:
                            assert torch.isfinite(value).all()
        for precision in ("fp32", "mixed", "bf16"):
            _check_empty_source(rank, 288, None, precision)
            _check_empty_source(rank, 256, 2, precision)
        native = get_ep_comm_module("torch_native")
        # Local expert output dtype cannot select a different combine protocol.
        for precision in ("mixed", "bf16"):
            inputs = x.clone().requires_grad_()
            pending = native.dispatch_tokens_async(inputs, ids, scores, 288, dist.group.WORLD, precision=precision)
            rows, _, state = native.finalize_dispatch_tokens(pending)
            output = native.combine_tokens(rows if rank else rows.float(), state)
            assert output.dtype == torch.bfloat16
            output.float().sum().backward()
            assert inputs.grad is not None and torch.isfinite(inputs.grad).all()

        # A different source dtype must select the same protocol everywhere.
        pending = native.dispatch_tokens_async(
            x if rank else x.float(), ids, scores, 288, dist.group.WORLD, precision="mixed"
        )
        assert pending.plan.precision == "fp32"
        with pytest.raises(ValueError, match="inconsistent native EP precision"):
            native.dispatch_tokens_async(
                x, ids, scores, 288, dist.group.WORLD, precision="mixed" if rank else "bf16"
            )
        bad_ids = ids.clone()
        if rank == 1:
            bad_ids[0, 0] = 288
        with pytest.raises(ValueError, match="EP rank 1"):
            get_ep_comm_module("torch_native").dispatch_tokens_async(x, bad_ids, scores, 288, dist.group.WORLD)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_torch_native_fp32_parity(tmp_path):
    assert uses_dispatch_ep("torch_native")
    mp.spawn(_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


def test_torch_native_single_owner(monkeypatch):
    """Check wire dtypes and compare with an independent, unsharded weighted sum."""
    wire = []

    def loopback(output, rows, *args, **kwargs):
        wire.append((rows.size(0), rows.dtype))
        output.copy_(rows)

    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "all_to_all_single", loopback)
    x = torch.tensor([[1.25, -0.75], [0.5, 2.0]])
    ids = torch.tensor([[1, 5, 4], [1, 0, -1]])
    scores = torch.tensor([[0.21, 0.0, 0.79], [0.4, 0.6, 0.0]])
    weights = torch.linspace(-1, 1, 288)
    y, _, dx, ds, dw = _run("torch_native", x, ids, scores, weights, False)
    assert [n for n, dtype in wire if dtype == torch.float32] == [2, 2, 2, 2]
    assert all(dtype == torch.float32 for _, dtype in wire if dtype.is_floating_point)

    for value in (x, scores, weights):
        value.requires_grad_()
    valid = (ids >= 0) & (scores != 0)
    expected = (x[:, None, :] * weights[ids, None] * scores.masked_fill(~valid, 0)[..., None]).sum(1)
    expected.square().sum().backward()
    torch.testing.assert_close((y, dx, ds, dw), (expected, x.grad, scores.grad, weights.grad))


def test_native_ep_loader_selection():
    from arctic_platform.model.loaders.flash_moe import Glm5NextOptions
    from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions

    for schema in (Glm5NextOptions, Qwen3_5MoeOptions):
        assert schema().ep_comm_backend == "deepep"
        assert schema(ep_comm_backend="torch_native").ep_comm_backend == "torch_native"


def _make_moe(num_experts, rank=None):
    from arctic_platform.model.implementations.moe.layers.moe import MoE
    from arctic_platform.model.implementations.moe.layers.moe import MoEArgs

    glm = num_experts == 288
    args = MoEArgs(
        num_experts=num_experts,
        num_shared_experts=int(glm),
        score_func="sigmoid" if glm else "softmax",
        route_norm=True,
        route_scale=2.5 if glm else 1.0,
        score_before_experts=False,
        fp32_router_logits=glm,
        top_k=8,
        use_grouped_mm=False,
    )
    model = MoE(args, dim=8, hidden_dim=4).bfloat16()
    model.set_ep_comm_backend("torch_native")
    model.experts._ep_group = dist.group.WORLD
    if rank is not None:
        for name, param in list(model.experts.named_parameters()):
            setattr(model.experts, name, torch.nn.Parameter(param.detach().chunk(2)[rank].clone()))
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(0.125)
        # Distinct gate scores and expert outputs make wrong IDs and missing gate gradients observable.
        model.router.gate.weight[-8:, 0] += torch.arange(1, 9) / 8
        model.experts.w2[::2].mul_(2)
    return model


def _check_empty_source(rank, num_experts, chunk_size, precision):
    """Rank 1 has no local tokens but must compute its share of rank 0's top-8 routes."""
    model = _make_moe(num_experts, rank)
    model.native_ep_precision = precision
    model.set_deepep_token_chunk_size(chunk_size)

    x = torch.ones((0 if rank else 3, 8), dtype=torch.bfloat16, requires_grad=True)
    # Prescribe routes on both owners, including on the final uneven chunk.
    ids = torch.tensor([0, 1, 2, 3, 4, 5, num_experts - 2, num_experts - 1]).expand(len(x), -1)
    with patch.object(torch, "histc", _cpu_histc):
        y = model(x.unsqueeze(0), routed_experts=ids.unsqueeze(0)).squeeze(0)
    assert y.shape == x.shape
    y.float().sum().backward()
    assert x.grad is not None and x.grad.shape == x.shape
    assert model.experts.w2.grad.abs().sum() > 0


@pytest.mark.parametrize("precision", ["fp32", "mixed", "bf16"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_ep_precision(monkeypatch, precision, dtype):
    fp, bf = torch.float32, torch.bfloat16
    wire = []

    def loopback(output, rows, *args, **kwargs):
        if rows.is_floating_point():
            wire.append((rows.size(1), rows.dtype))
        output.copy_(rows)

    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "all_to_all_single", loopback)
    x = torch.tensor([[1.23456, 3.125, -0.9]], dtype=dtype)
    scores = torch.tensor([[0.33325, 0.66675]])
    args = (x, torch.tensor([[1, 2]]), scores, torch.linspace(-1, 1, 288, dtype=dtype), False)
    result = _run("torch_native", *args, precision=precision)
    if dtype == fp or precision == "fp32":
        assert wire == [(5, fp), (3, fp), (3, fp), (5, fp)]
    else:
        # Dispatch, scores, combine, combine backward, dispatch backward, score gradients.
        partial = fp if precision == "mixed" else bf
        assert wire == [(3, bf), (2, fp), (3, partial), (3, bf), (3, partial), (2, fp)]
    if precision != "bf16" or dtype == fp:
        torch.testing.assert_close(result, _run("torch_native", *args), rtol=0, atol=0)


@pytest.mark.parametrize("loader", ["glm5_next", "qwen3_5_moe"])
def test_native_precision_options(loader):
    from arctic_platform.model.config import ModelSpec
    from arctic_platform.model.config import ParallelismConfig
    from arctic_platform.model.loaders.flash_moe import _FlashLoadOptions
    from arctic_platform.model.loaders.qwen3_5_moe import Qwen3_5MoeOptions

    def spec(backend, precision):
        return ModelSpec(
            model_path_or_name="local",
            loader=loader,
            parallelism=ParallelismConfig(expert_parallel=8),
            loader_options={"ep_comm_backend": backend, "native_ep_precision": precision},
        )

    schema = _FlashLoadOptions if loader == "glm5_next" else Qwen3_5MoeOptions
    for precision in ("fp32", "mixed", "bf16"):
        options = schema.model_validate(spec("torch_native", precision).loader_options)
        assert options.native_ep_precision == precision
    with pytest.raises(ValueError, match="native_ep_precision"):
        spec("uccl", "mixed")


@pytest.mark.parametrize("family,attention", [("glm5_next", "sparse_mla"), ("qwen3_5_moe", "flash_attention_3")])
def test_worker_native_precision(monkeypatch, family, attention):
    from arctic_platform.model import loader, moe_spec
    from arctic_platform.model.loaders import flash_moe, qwen3_5_moe  # noqa: F401

    text_type = family + "_text"
    monkeypatch.setattr(loader, "_load_hf_config", lambda _: {"text_config": {"model_type": text_type}})
    monkeypatch.setattr(moe_spec, "hf_text_model_type", lambda _: text_type)
    config = {
        "ep_size": 8,
        "attn_implementation": attention,
        "model_options": {"moe": {"comm_backend": "torch_native", "native_ep_precision": "mixed"}},
    }
    spec = moe_spec.ds_worker_moe_model_spec("local", config)
    assert spec.loader == family
    assert spec.loader_options["native_ep_precision"] == "mixed"
    config["prime_rl"] = {"native_ep_precision": "fp32"}
    with pytest.raises(ValueError, match="conflicting model_options"):
        moe_spec.ds_worker_moe_model_spec("local", config)


def _cpu_histc(ids, *args, **kwargs):
    # Torch's CPU histogram lacks Long support. Only cast the usage counters, never the routing IDs.
    return ids.float().histc(*args, **kwargs)


def _check_router_replay(rank, num_experts, mode, precision):
    from arctic_platform.model.implementations.gpu.router_replay_recompute import install_self_router_replay
    from arctic_platform.model.implementations.moe.layers.moe import ROUTER_REPLAY_FRESH

    model = _make_moe(num_experts, rank)
    if num_experts == 256:
        model.set_deepep_token_chunk_size(2)
    x = torch.ones(1, 3 - rank, 8, dtype=torch.bfloat16)
    x[0, :, 1] = torch.arange(x.size(1)) + 3 * rank
    x.requires_grad_()
    captured = torch.tensor([0, 1, 2, 3, 4, 5, 6, num_experts - 1]).expand(1, x.size(1), -1).clone()
    fresh = torch.arange(num_experts - 1, num_experts - 9, -1)
    expected = captured.clone()
    if mode == "partial":
        captured[:, -1] = ROUTER_REPLAY_FRESH
        expected[:, -1] = fresh
    elif mode == "self":
        # All fresh tokens choose the last eight experts, leaving owner 0 idle.
        captured = None
        expected[:] = fresh

    # Eager reference uses fully resolved IDs and the existing dispatcher.
    model.set_ep_comm_backend("nccl")
    reference = model(x, routed_experts=expected)
    reference.float().square().sum().backward()
    grads = {name: param.grad for name, param in model.named_parameters()}
    dx = x.grad
    assert grads["router.gate.weight"].abs().sum() > 0
    model.zero_grad(set_to_none=True)
    x.grad = None

    model.set_ep_comm_backend("torch_native")
    model.native_ep_precision = precision
    if mode != "captured":
        assert install_self_router_replay(model) == 1
    if mode == "partial":
        model.router.enable_fresh_replay_routing()
    seen = []
    model.router.register_forward_hook(lambda module, args, out: seen.append(out[1].detach().clone()))
    result = checkpoint(model, x, captured, use_reentrant=False, early_stop=False)
    # Bias affects selection only. A fresh top-k during recompute would now pick different experts.
    model.expert_bias[:8].fill_(10)
    result.float().square().sum().backward()
    assert len(seen) == 2
    for ids in seen:
        torch.testing.assert_close(ids, expected.flatten(0, 1))
    torch.testing.assert_close(result, reference, rtol=0, atol=0)
    torch.testing.assert_close(x.grad, dx, rtol=0, atol=0)
    torch.testing.assert_close({name: p.grad for name, p in model.named_parameters()}, grads, rtol=0, atol=0)


def _replay_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        with patch.object(torch, "histc", _cpu_histc):
            for num_experts in (288, 256):
                for mode in ("captured", "partial", "self"):
                    for precision in ("fp32", "mixed"):
                        _check_router_replay(rank, num_experts, mode, precision)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_native_ep_router_replay(tmp_path):
    mp.spawn(_replay_worker, args=((tmp_path / "store").as_uri(),), nprocs=2)


@pytest.mark.parametrize("num_experts", [288, 256])
@pytest.mark.parametrize("precision", ["fp32", "mixed"])
@pytest.mark.parametrize("self_replay", [False, True])
def test_replay_keeps_zero_weight_routes(monkeypatch, num_experts, precision, self_replay):
    """A replayed expert score crosses the FP32 underflow boundary on checkpoint recompute."""
    from arctic_platform.model.implementations.gpu.router_replay_recompute import install_self_router_replay

    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "all_to_all_single", lambda output, rows, *args, **kwargs: output.copy_(rows))
    monkeypatch.setattr(torch, "histc", _cpu_histc)
    model = _make_moe(num_experts)
    model.native_ep_precision = precision
    x = torch.ones(1, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.arange(8).view(1, 1, 8)
    if self_replay:
        assert install_self_router_replay(model) == 1
        # Select expert 0 first even though its unbiased gate probability underflows.
        model.expert_bias[0] = 10
        ids = None
    scores, counts = [], []
    model.router.register_forward_hook(lambda module, args, out: scores.append(out[0][0, 0].item()))
    model.experts.register_forward_pre_hook(lambda module, args: counts.append(args[1].sum().item()))
    offset = torch.zeros(num_experts)
    gate_logits = model.router.gate_logits
    monkeypatch.setattr(model.router, "gate_logits", lambda hidden: gate_logits(hidden).float() + offset)
    offset[0] = -120
    result = checkpoint(model, x, ids, use_reentrant=False, early_stop=False)
    offset[0] = -80
    result.float().sum().backward()
    assert scores[0] == 0 < scores[1]
    assert counts == [8, 8]
    assert torch.isfinite(x.grad).all()
