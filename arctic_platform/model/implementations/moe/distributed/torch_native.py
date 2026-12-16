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

"""Synchronous per-rank EP with FP32 transport and no persistent communication state.

Set ep_comm_backend="torch_native" and disable combine replay. The async entry
point follows the shared dispatcher interface but finishes the exchange inline.
Expert computation retains the input dtype. Keep gathers and sums in FP32 so
the reverse exchange also carries FP32 partial gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist

from ..routing_weights import apply_routing_weights
from ..token_combine import gather_token_rows, sum_rows_by_token


@dataclass(frozen=True)
class _Exchange:
    send: list[int]
    recv: list[int]
    group: dist.ProcessGroup

    def reverse(self) -> _Exchange:
        return _Exchange(self.recv, self.send, self.group)

    def transfer(self, rows: torch.Tensor) -> torch.Tensor:
        output = rows.new_empty((sum(self.recv), *rows.shape[1:]))
        dist.all_to_all_single(output, rows.contiguous(), self.recv, self.send, group=self.group)
        return output


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, plan: _Exchange) -> torch.Tensor:
        ctx.reverse = plan.reverse()
        return plan.transfer(rows)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):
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
) -> _PendingDispatchState:
    world = dist.get_world_size(group)
    if num_experts <= 0 or num_experts % world:
        raise ValueError("Expert count must be divisible by EP size")
    local_experts = num_experts // world
    valid = (selected_experts_indices >= 0) & (top_scores != 0)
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
    received_counts = torch.empty_like(counts)
    dist.all_to_all_single(received_counts, counts, group=group)
    recv = received_counts.tolist()
    if -1 in recv:
        raise ValueError(f"EP rank {recv.index(-1)} routed to an expert outside [0, {num_experts})")
    plan = _Exchange(counts.tolist(), recv, group)
    belongs = valid[tokens] & (destinations[tokens] == ranks[:, None])
    indices = (selected_experts_indices[tokens] % local_experts).masked_fill(~belongs, -1)
    scores = top_scores.float()[tokens].masked_fill(~belongs, 0)
    # A single differentiable exchange keeps score and activation gradients
    # in lockstep even on owners with no assigned experts.
    rows = gather_token_rows(hidden_states.float(), tokens)
    packed = _AllToAll.apply(torch.cat((rows, scores), dim=1), plan)
    received_hidden, received_scores = packed.split((rows.size(1), scores.size(1)), dim=1)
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
    # Round only after the cross-owner fold.
    received = sum_rows_by_token(hidden_states.float(), state.permuted_indices, state.num_recv_tokens)
    pending = state.pending
    if torch.is_grad_enabled() and state.num_recv_tokens == 0:
        # Keep both backward exchanges live even for a detached empty expert output.
        received = received + pending.hidden_states[:0].sum()
    returned = _AllToAll.apply(received, pending.plan.reverse())
    return sum_rows_by_token(returned, pending.sent_token_ids, pending.num_input_tokens).to(hidden_states.dtype)


def sync_combine() -> None:
    """Synchronous PyTorch collectives need no additional stream management."""


def configure_num_sms(num_sms: int) -> None:
    """The process group owns communication scheduling."""
