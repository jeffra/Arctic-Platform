# Native expert parallelism for Arctic

**Recommendation.** Keep UCCL available for existing jobs. Start with opt-in, synchronous `torch_native` and FP32 transport. Qualify mixed precision independently for each model and placement. Change defaults only after reviewing multi-node stability, training numerics, throughput and peak memory together.

This document lives on a planning branch based on `main`. The implementation is in three stacked draft PRs. Use the [PR #3 snapshot](https://github.com/jeffra/Arctic-Platform/tree/e70059c07e9d440c01fd7cb9a6f0255e2a12d24e) to evaluate all three changes together.

## Why add another backend?

[UCCL #1226](https://github.com/uccl-project/uccl/pull/1226) describes a way to lose an EFA completion when a poll batch fills. A missing receive notification can disrupt sequence tracking and contribute to duplicate-sequence errors. The report does not establish the cause of every incident. The relevant signal here is completion loss or a sequence error, even if the job never hangs.

Native EP uses PyTorch process-group all-to-all operations, bypassing UCCL-EP's polling loop. GPU jobs still depend on the selected process group and network transport. Verify that traffic actually crosses EFA. Compare with a UCCL build containing the proposed fix so we can distinguish the value of the patch from the value of switching backends.

## Target workloads

Use BF16 model weights and activations. The transport setting controls the exchange between ranks. Keep router math, expert kernels, shared experts and optimizer settings fixed within each comparison.

| Workload | Arctic loader | Routed experts | Routing | Specific coverage |
| --- | --- | ---: | --- | --- |
| GLM-5.3-Flash | `glm5_next` | 288 | Sigmoid, top 8 | Routing scale, shared expert and per-layer replay alongside sparse attention |
| Qwen 35B-A3B using the Qwen3.5 MoE architecture | `qwen3_5_moe` | 256 | Softmax, top 8 | Separate shared expert, uneven token chunks and fresh routing |

Confirm the exact checkpoint revision and loader before each run. EP size must divide the routed expert count. EP=8 and EP=16 work for both layouts. Record rank placement because EP=8 can stay entirely within one eight-GPU node.

## Implementation stack

| Draft and branch | Scope | Review focus |
| --- | --- | --- |
| [#1 — Native FP32 dispatch](https://github.com/jeffra/Arctic-Platform/pull/1) · `torch-native-ep-fp32` | Send one row per token and destination rank. Pack FP32 activations and scores, run local experts at model precision, and return FP32 partial sums. | All ranks participate in forward and backward, including empty sources, idle owners and uneven chunks. Check temporary buffer costs. |
| [#2 — Transport precision](https://github.com/jeffra/Arctic-Platform/pull/2) · `torch-native-ep-precision` | Add per-job presets in the loaders and worker. Agree on the protocol during split exchange. | Reject conflicting presets across ranks. Fall back to FP32 collectively when any source has non-BF16 activations. |
| [#3 — Router replay](https://github.com/jeffra/Arctic-Platform/pull/3) · `torch-native-ep-router-replay` | Derive dispatch membership from valid expert IDs during replay, even if a score underflows to zero. | Keep split sizes and expert counts stable across recomputation. The regression test previously saved seven rows and recomputed eight. |

Review and land in order. After each parent lands, retarget the next draft to `main`, reconcile the history if squashed, and rerun its tests. Existing DeepEP and UCCL selections remain available. The public loaders retain their DeepEP default.

### Precision policy

| Preset | Dispatch | Combine | Backward through combine | Backward through dispatch |
| --- | --- | --- | --- | --- |
| `fp32` (native default) | FP32 | FP32 | FP32 | FP32 |
| `mixed` | BF16 | FP32 | BF16 | FP32 |
| `bf16` (experimental) | BF16 | BF16 | BF16 | BF16 |

Scores, score gradients and token accumulations stay FP32. Mixed preserves FP32 for both transfers carrying partial sums. For equal shapes it saves 25% of logical activation bytes across the four transfers relative to FP32. Separate score exchanges add collective launches. Measure the net effect. Experimental BF16 rounds partial sums before transfer and needs separate numerical qualification.

### Opt in on the implementation stack

For a model with expert parallelism enabled, pass these loader options on the PR #3 branch.

```python
loader_options = {
    "ep_comm_backend": "torch_native",
    "native_ep_precision": "fp32",
}
```

The equivalent on-prem worker settings are `model_options.moe.comm_backend` and `model_options.moe.native_ep_precision`. Set the same preset across the EP group. Avoid conflicting overrides in `prime_rl`.

- **Rollout router replay** supplies captured expert IDs. The trainer recomputes differentiable gate weights. For partial captures, enable fresh routing for missing tokens before using the `-1` sentinel.
- **Checkpoint self-replay** uses `router_replay_recompute` to retain the original forward's choices during full activation recomputation. Exercise it on fresh and partially captured batches.
- **Combine replay** caches the combined activation to skip a repeated exchange. Keep `combine_replay=False` with native EP. Account for the repeated combine when measuring full checkpointing.

## Evidence so far

At the PR #3 snapshot, 20 focused CPU tests passed, including eight underflow regressions. Two distributed test workers also passed with two in-process PyTorch CPU ranks. In 12 replay cases, outputs and input, router and expert gradients matched Arctic's eager `nccl` dispatcher implementation exactly on CPU. The tests use reduced-width MoE layers and synthetic routes.

Gloo socket initialization was blocked in the development environment. Run the complete file on a socket-enabled host with `python -m pytest -q tests/model/test_torch_native_ep.py`. GPU NCCL, EFA, full-model training and real rollout replay remain unverified. No speedup or stability advantage has been demonstrated.

## Proposed follow-up PRs

The numbers below indicate suggested sequencing. No follow-up PRs have been opened.

### 4. Add distributed numerical parity tests

- Run Gloo in CI and add a GPU test using a real NCCL process group. Compare a small unsharded reference, native FP32 and native mixed using identical weights, inputs, upstream gradients and resolved expert IDs.
- Cover both model layouts, extreme skew, empty ranks, uneven chunks, zero weights, full checkpointing and partial replay. Compare expert IDs and counts exactly across forward and recompute. Verify that every rank completes backward.
- Report max absolute and relative L2 errors for outputs and input, gate and expert gradients. Calibrate tolerances against repeated reference runs before evaluating candidates. Fail on nonfinite values, changed replay assignments or unexplained gradient drift.

### 5. Build a reproducible EFA benchmark and soak test

- Compare deployed UCCL, UCCL with #1226, native FP32 and native mixed. Include DeepEP where supported. Pin software revisions, GPU type, network plugin, rank placement and workload. Verify the selected network path in logs.
- Start with an intra-node control, then span nodes at the same EP degree and repeat at production scale. Replay the same route trace across backends. Include balanced, concentrated and bursty traffic, production sequence lengths and chunk boundaries.
- Record warmup separately. Report tokens/s, p50 and p99 step time, dispatch and combine time in both directions, peak allocated and reserved memory, per-rank token imbalance, and completed steps per GPU-hour. Log sequence errors, timeouts, retries and aborts with rank and step.
- Require comparable exposure across builds. Set the run length from historical incident frequency and report total steps and GPU-hours even for clean runs. Investigate every sequence error or stalled collective before expanding use.

### 6. Qualify full-model RL training and rollback

- For each model, start every backend from the same checkpoint, optimizer state and packed batches. First freeze rollout routes to isolate transport. Then test live rollouts, missing captures, checkpoint restart and the production sequence-parallel layout.
- Compare loss, token log probabilities, KL, gradient norms and parameter updates against repeated UCCL runs. Check GLM's replay layer indexing with sparse attention and Qwen's separate shared expert end to end.
- Canary FP32 first. Advance mixed only if it meets the numerical, reliability and memory criteria and provides a measured benefit. Agree on the throughput budget before running. Keep separate decisions for each model.
- On regression, stop the affected job, restore its known-good UCCL configuration, remove native precision overrides and resume from a verified checkpoint. Rehearse this before widening the rollout.

### 7. Optimize only measured bottlenecks

Use traces from step 5 to choose one change at a time. Candidates include reducing host synchronization and packing allocations, overlapping chunk communication with expert compute, or adding combine replay if repeated combines dominate. For overlap, test stream lifetimes and collective ordering on empty ranks. For combine replay, measure retained activation memory and test multiple outstanding checkpoint frames. Keep the synchronous path as the comparison and fallback.

## Decision

Publish results by model, EP placement, backend revision and precision. If patched UCCL meets reliability and performance goals, keep it as the deployed baseline. If native EP earns a rollout, retain explicit backend selection through the migration. Treat any default change or removal of a legacy backend as a separate review.
