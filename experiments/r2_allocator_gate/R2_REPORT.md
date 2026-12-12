# R2 gate report (2026-12-12)

All numbers: label S. See `README.md` for what is assumed. Tables: `R2_results.md`. Seed noise (`noise_check.md`): standard deviation of "gain" about 3%, of mean concurrency about 0.5%, over 6 seeds of request order and liveness sampling. Differences under about 8% are not interpreted.

## 1. Does physical capacity depend on the allocator configuration? Yes, strongly in some regimes
Examples (7B MATH lengths, 32k-token pool, R-KV budget 512, block size 16; full cache holds 9 requests):

| Allocator and liveness model | running requests | gain over full cache |
|---|---|---|
| token eviction, no reclamation, evicted tokens scattered (runs of 1) | 38 | 2.56 |
| token eviction, no reclamation, evicted runs of 32 | 58 | 4.19 |
| token eviction + repacking | 58 | 4.19 |
| whole-block eviction | 58 | 4.19 |

- **Reclamation matters.** Without reclamation and with scattered eviction, the allocated memory is 1.6 to 2.3 times the live tokens at budget 512 (fragmentation factor, all block sizes and pools tested). Repacking raises the capacity gain over this case by 1.17 to 3.33 times (median 1.40; largest for 1.5B MATH, budget 512: 4.69 against 15.6 at block 16 and 64k pool). This agrees in direction with vToken's report (R) of 40% to 60% waste. It confirms the mechanism in Mini-vLLM's own block manager. It does not add a new fact.
- **Block size matters through two paths.** (a) Coarse blocks (256 tokens) make the last, partly filled block a large share of a 512-token budget: repacking gives gain 3.05 at block 256 against 4.19 at block 16 (7B, 32k pool, budget 512). (b) Without reclamation, runs of evicted tokens of length 32 empty a 16-token block but not a 256-token block, so a clustered policy loses its advantage at large blocks (4.19 at block 16, 2.40 at block 256).
- **Summary count.** In 24 of 36 (model, pool, config, liveness) cases the gain at block size 8 differs from the gain at block size 256 by more than 10%.
- **Whole-block eviction** keeps the capacity of repacking and has no copy cost, but its effect on accuracy and termination is unknown here (the replay cannot test it).

## 2. Does this change the relative effectiveness of existing policies?
- **Across budgets of one policy: no.** Ranking of {full, 512, 1024, 2048} by saturated correct throughput is 512 > 1024 > 2048 > full cache in all 12 (model, pool, liveness) combinations, at every block size. Allocator settings change the size of the gains, not their order.
- **Across policies at equal logical budget: it can.** With no reclamation, a policy that evicts scattered tokens and one that evicts clustered runs, at the same budget, differ by up to 3.3 times in capacity (7B, 32k pool, block 16: 2.56 against 4.19, a factor 1.6; 1.5B MATH, 64k pool: 4.69 against 15.6). With reclamation they tie. So **equal logical budgets do not mean equal physical capacity**, and the order of two policies can depend on the allocator. A scattered policy at budget 512 matches a clustered policy at budget 1,024 (2.56 against 2.55) at block 16. This is a statement about assumed liveness patterns. vToken reports that real policies differ in this way (Scissorhands gains much more from reclamation than H2O does) (R). Whether R-KV and other reasoning policies are scattered or clustered is **not known**; the released records cannot tell.
- **Length inflation does not erase the gain here.** The replay uses the policy's own longer outputs (R-KV 512 on 7B MATH: mean 4,112 tokens against 2,593 for the full cache; 10% truncated). Gains of 2.4 to 5.9 remain at budget 512 with reclamation.

## 3. Checks that passed
- Full-cache replay equals the real `Scheduler` + `BlockManager` loop on 6 configurations (same number of steps and preemptions). A guard (first decode token must fit) was needed in both and is described in `test_replay.py`.
- Fragmentation ordering sanity: scattered token eviction gives a fragmentation factor 2.1 against 1.01 after repacking (one request, budget 1024, block 16).
- Noise: small (see above).

## 4. Limits and negative results
- The central unknown (the real token-liveness structure of reasoning policies) is an assumption. The headline mode differences depend on it.
- Equal step time, free recompute, closed batch, one pool shape, one length distribution (MATH, 100 prompts), two models of one family. Preemption counts are large at the 32k pool (thousands), so the "gain" there partly measures thrashing that costs real time but none here.
- No test of eviction granularity on accuracy or termination. This is the part of R2 that could be new, and it needs real runs.
- The effect is largely predictable from vToken and KV-Compress. The replay adds nothing on novelty.
- BlockManager cannot free single blocks and has no token-level eviction. Using it for real R2 experiments needs a small API addition (the helper here is about 8 lines) and eviction hooks in the runner. The Triton and real-model paths remain unverified on a GPU.

## 5. Verdict for R2
- **Feasibility:** high. CPU-only, minutes, exact accounting with the real allocator.
- **Effect size:** material (1.17 to 3.33 times between reclaiming and non-reclaiming allocators at a fixed budget; 24 of 36 cases above 10% between block sizes 8 and 256).
- **Novelty of the effect itself:** low. Expected from vToken (R) and KV-Compress (R).
- **Open and potentially new:** (1) the measured liveness structure of reasoning-trace eviction in real policies; (2) whether whole-block or coarse-granularity eviction changes termination and accuracy; (3) the interaction with preemption at realistic pool sizes. Items (1) and (2) need a GPU, one small trace-collection run, and are not done.
