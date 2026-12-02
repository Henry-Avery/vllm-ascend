# DCP-aware MLA KV transfer coalescing (proposal only)

## Motivation
The AscendStore feature documentation describes component-segment fallback for DCP. Investigate whether full-block MLA transfers can safely coalesce adjacent NoPE/RoPE segments without staging copies. This is a hypothesis, not a measured speedup.
Reference: https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/kv_cache_pool_ascend_store.md
Related but distinct packing approach: https://github.com/sgl-project/sglang/pull/35762

## Gate 0: establish baseline
Record upstream and fork SHA, CANN/torch_npu versions, device and connector backend. Locate actual descriptor builder, DCP fallback, reader/writer object format and namespace. Search open and merged PRs for equivalent work. Stop if already implemented or if no eligible layout exists.

## Minimal scope
MLA, PCP=1, DCP=2/4/8, equal TP on both sides, full blocks, non-layerwise transfers. Keep all other paths unchanged. Do not depend on FlashMLA or MRV2 changes unless source inspection proves necessary.

## Proposed algorithm
Generate existing descriptors first. Merge neighboring segments only when source and destination byte ranges are both adjacent, ownership, object identity, permissions and lifetime agree, and no padding or component boundary violates the storage protocol. For object-store APIs, require compatible reader/writer object format and versioned namespace; otherwise retain fallback. Never merge solely because source addresses are adjacent.

## CPU validation
Use synthetic byte buffers and a reference interpreter for baseline and coalesced plans. Compare destination bytes exactly, untouched sentinel regions, total transferred bytes and ownership. Cover interleave 1 and block-size, DCP 1/2/4/8, shuffled physical pages, gaps, differing dtype byte sizes, unequal destination order, partial blocks, invalid descriptors and incompatible object formats. Randomized tests must preserve baseline semantics. Assert fallback for unsupported cases.

## A5 validation
Use same commit, model, cache layout, connector configuration and workload for baseline and opt-in candidate. Start with synthetic full-block transfers, then a supported MLA model with AscendStore. Test DCP 1/2/4/8 as hardware permits, block counts 1/16/128/512, cold and warm cache, store and load. Use warmup 20 and at least 100 measured iterations per microbenchmark, report median/p95 and repeated runs. Compare KV bytes/checksums, deterministic token output against baseline, descriptor count, host planning time, transfer latency, effective bandwidth, TTFT and peak memory. Record profiler traces and actual fallback rate. No fabricated results.

## Proposed acceptance gates (review before implementation)
- Exact byte equivalence and no writes outside destination ranges.
- Unsupported layouts preserve baseline behavior.
- Eligible two-component contiguous blocks reduce descriptors by 50% in the simple case.
- Target at least 5% median transfer latency improvement on a representative descriptor-bound workload; no material regression (proposed 2% tolerance) on controls. Report noise and confidence; do not claim benefit if not reproducible.
- No new staging buffer or default behavior change until validated.

## Status
Design/validation plan only. No production implementation, CPU tests, A5 runs or duplicate-PR audit completed. Review tomorrow before coding. If object format prevents safe coalescing, stop or redesign as a separate protocol proposal.
