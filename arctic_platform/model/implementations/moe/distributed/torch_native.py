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

"""Synchronous per-rank EP with configurable transport and no persistent communication state.

Set ep_comm_backend="torch_native" and disable combine replay. The async entry
point follows the shared dispatcher interface but finishes the exchange inline.
With BF16 experts, native_ep_precision chooses the floating-point wire format:
  fp32 (default) keeps all transfers in FP32.
  mixed sends BF16 inputs and output gradients, preserving FP32 partial sums.
  bf16 also rounds owner partial sums and input gradients before transfer.
Scores and their gradients, local sums and cross-owner accumulation stay FP32.
Other activation dtypes use the original FP32 path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from ..config import NativeEPPrecision
from ..routing_weights import apply_routing_weights
from ..token_combine import gather_token_rows, sum_rows_by_token


@dataclass(frozen=True)
class _Exchange:
    send: list[int]
    recv: list[int]
    group: dist.ProcessGroup
    precision: NativeEPPrecision

    def reverse(self) -> _Exchange:
        return _Exchange(self.recv, self.send, self.group, self.precision)

    def transfer(self, rows: torch.Tensor) -> torch.Tensor:
        output = rows.new_empty((sum(self.recv), *rows.shape[1:]))
        dist.all_to_all_single(output, rows.contiguous(), self.recv, self.send, group=self.group)
        return output


class _Dispatch(torch.autograd.Function):
    """Keep both branches in one autograd node to enforce collective order."""

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, scores: torch.Tensor, plan: _Exchange):
        ctx.reverse = plan.reverse()
        return plan.transfer(rows.bfloat16()).float(), plan.transfer(scores)

    @staticmethod
    def backward(ctx: Any, grad_rows: torch.Tensor, grad_scores: torch.Tensor):
        plan = ctx.reverse
        if plan.precision == "bf16":
            grad_rows = grad_rows.bfloat16()
        return plan.transfer(grad_rows).float(), plan.transfer(grad_scores), None


class _AllToAll(torch.autograd.Function):
    """FP32 packed dispatch or return of owner sums to the token source."""

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, plan: _Exchange) -> torch.Tensor:
        ctx.reverse = plan.reverse()
        if plan.precision == "bf16":
            return plan.transfer(rows.bfloat16()).float()
        return plan.transfer(rows)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):
        # The output cast in combine_tokens means these gradients have already
        # passed through BF16. Send them before gathering expert contributions.
        if ctx.reverse.precision != "fp32":
            return ctx.reverse.transfer(grad.bfloat16()).float(), None
        return ctx.reverse.transfer(grad), None


@dataclass
class _PendingDispatchState:
    hidden_states: torch.Tensor
    hidden_dtype: torch.dtype
    indices: torch.Tensor
    scores: torch.Tensor
    counts: torch.Tensor
    sent_token_ids: torch.Tensor
    plan: _Exchange
    num_input_tokens: int
    score_before_experts: bool


@dataclass
class _DispatchState:
    pending: _PendingDispatchState
    permuted_indices: torch.Tensor
    permuted_scores: torch.Tensor | None
    num_recv_tokens: int


def dispatch_tokens_async(
    hidden_states: torch.Tensor,
    selected_experts_indices: torch.Tensor,
    top_scores: torch.Tensor,
    num_experts: int,
    group: dist.ProcessGroup,
    *,
    score_before_experts: bool = True,
    precision: NativeEPPrecision = "fp32",
    preserve_routes: bool = False,
) -> _PendingDispatchState:
    world = dist.get_world_size(group)
    if num_experts <= 0 or num_experts % world:
        raise ValueError("Expert count must be divisible by EP size")
    local_experts = num_experts // world
    # Replay fixes IDs, but recomputed scores can cross the underflow boundary.
    # Use IDs alone for the split sizes and expert counts in that case.
    valid = selected_experts_indices >= 0
    if not preserve_routes:
        valid = valid & (top_scores != 0)
    destinations = selected_experts_indices.clamp(0, num_experts) // local_experts
    destinations = destinations.masked_fill(~valid, 0)
    # Sorting (owner, token) keys gives one row per destination in split order.
    # Use a nonzero stride even when this rank has no input rows.
    stride = max(1, hidden_states.shape[0])
    token_ids = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    keys = (destinations.long() * stride + token_ids[:, None])[valid].unique(sorted=True)
    ranks, tokens = keys // stride, keys % stride
    counts = torch.bincount(ranks, minlength=world)
    # bincount's minlength is only a lower bound. A bad replay ID on one
    # source must not change the collective shape or strand the other ranks.
    if counts.numel() != world:
        counts = counts.new_full((world,), -1)
    # Advertise the protocol in the existing split exchange. Choosing locally
    # can pair one packed FP32 send with two separate mixed-precision receives.
    policy = {"fp32": 0, "mixed": 1, "bf16": 2}.get(precision, -1)
    meta = torch.stack(
        (counts, torch.full_like(counts, policy), torch.full_like(counts, int(hidden_states.dtype == torch.bfloat16))),
        dim=1,
    )
    received = torch.empty_like(meta)
    dist.all_to_all_single(received, meta, group=group)
    recv, policies, bf16_inputs = received.T.tolist()
    if -1 in recv:
        raise ValueError(f"EP rank {recv.index(-1)} routed to an expert outside [0, {num_experts})")
    if policy < 0 or any(peer != policy for peer in policies):
        raise ValueError(f"Invalid or inconsistent native EP precision across ranks: {policies}")
    if not all(bf16_inputs):
        precision = "fp32"
    plan = _Exchange(counts.tolist(), recv, group, precision)
    belongs = valid[tokens] & (destinations[tokens] == ranks[:, None])
    indices = (selected_experts_indices[tokens] % local_experts).masked_fill(~belongs, -1)
    scores = top_scores.float()[tokens].masked_fill(~belongs, 0)
    # A single differentiable exchange keeps score and activation gradients
    # in lockstep even on owners with no assigned experts.
    rows = gather_token_rows(hidden_states.float(), tokens)
    if precision == "fp32":
        packed = _AllToAll.apply(torch.cat((rows, scores), dim=1), plan)
        received_hidden, received_scores = packed.split((rows.size(1), scores.size(1)), dim=1)
    else:
        received_hidden, received_scores = _Dispatch.apply(rows, scores, plan)
    received_indices = plan.transfer(indices)
    expert_counts = torch.bincount(received_indices[received_indices >= 0], minlength=local_experts).int()
    return _PendingDispatchState(
        received_hidden,
        hidden_states.dtype,
        received_indices,
        received_scores,
        expert_counts,
        tokens,
        plan,
        hidden_states.shape[0],
        score_before_experts,
    )


def finalize_dispatch_tokens(pending: _PendingDispatchState) -> tuple[torch.Tensor, torch.Tensor, _DispatchState]:
    mask = pending.indices >= 0
    order = torch.argsort(pending.indices[mask], stable=True)
    tokens = torch.arange(len(pending.hidden_states), device=pending.hidden_states.device)
    permuted_indices = tokens.repeat_interleave(mask.sum(dim=1))[order]
    hidden = gather_token_rows(pending.hidden_states, permuted_indices).to(pending.hidden_dtype)
    scores = pending.scores[mask][order]
    if pending.score_before_experts:
        hidden = apply_routing_weights(hidden, scores)
        scores = None
    state = _DispatchState(pending, permuted_indices, scores, len(pending.hidden_states))
    return hidden, pending.counts, state


def combine_tokens(hidden_states: torch.Tensor, state: _DispatchState, replay=None) -> torch.Tensor:
    if replay is not None:
        raise NotImplementedError("torch_native dispatch does not support combine replay")
    if state.permuted_scores is not None:
        hidden_states = apply_routing_weights(hidden_states, state.permuted_scores)
    # Accumulate locally in FP32 regardless of wire precision.
    received = sum_rows_by_token(hidden_states.float(), state.permuted_indices, state.num_recv_tokens)
    pending = state.pending
    if torch.is_grad_enabled() and state.num_recv_tokens == 0:
        # Keep both backward exchanges live even for a detached empty expert output.
        received = received + pending.hidden_states[:0].sum()
    # The source owns the output. A local expert (including an empty one)
    # can produce FP32 rows without changing the agreed protocol. In the
    # reduced modes, cast only after summing all owner contributions.
    returned = _AllToAll.apply(received, pending.plan.reverse())
    dtype = hidden_states.dtype if pending.plan.precision == "fp32" else pending.hidden_dtype
    return sum_rows_by_token(returned, pending.sent_token_ids, pending.num_input_tokens).to(dtype)


def sync_combine() -> None:
    """Synchronous PyTorch collectives need no additional stream management."""


def configure_num_sms(num_sms: int) -> None:
    """The process group owns communication scheduling."""
