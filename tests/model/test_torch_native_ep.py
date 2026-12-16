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

"""Distributed FP32 transport parity with Arctic's nccl dispatcher on CPU."""

from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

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


def _check_empty_source(rank, num_experts, chunk_size, precision):
    """Rank 1 has no local tokens but must compute its share of rank 0's top-8 routes."""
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
    model.native_ep_precision = precision
    model.set_deepep_token_chunk_size(chunk_size)
    model.experts._ep_group = dist.group.WORLD
    for name, param in list(model.experts.named_parameters()):
        setattr(model.experts, name, torch.nn.Parameter(param.detach().chunk(2)[rank].clone()))
    with torch.no_grad():
        for param in model.parameters():
            param.fill_(0.125)

    x = torch.ones((0 if rank else 3, 8), dtype=torch.bfloat16, requires_grad=True)
    # Prescribe routes on both owners, as in router replay. CPU histc lacks Long support.
    ids = torch.tensor([0, 1, 2, 3, 4, 5, num_experts - 2, num_experts - 1]).expand(len(x), -1)
    logits = model.router.gate_logits(x).float()
    probs = logits.sigmoid() if glm else logits.softmax(dim=1)
    selected = probs.gather(1, ids)
    scores = selected / selected.sum(1, keepdim=True) * args.route_scale
    y = model._run_deepep_routed_experts(x, ids, scores)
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
