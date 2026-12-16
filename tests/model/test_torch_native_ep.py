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


def _run(backend, x, ids, scores, weights, before):
    ep = get_ep_comm_module(backend)
    x, scores, weights = (v.clone().requires_grad_() for v in (x, scores, weights))
    pending = ep.dispatch_tokens_async(x, ids, scores, 288, dist.group.WORLD, score_before_experts=before)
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
        _check_empty_source(rank, 288, None)
        _check_empty_source(rank, 256, 2)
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


def _check_empty_source(rank, num_experts, chunk_size):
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
