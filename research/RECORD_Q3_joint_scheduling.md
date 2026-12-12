# Research record: joint reasoning and serving optimization (Q3)

Status: exploratory simulations and a design note. No real serving system was measured. The least developed of the three directions. Written 2026-12-12 from `experiments/q3_joint_scheduling/`. Not approved by any research group.

## 1. Research problem
Reasoning requests spend many samples and long generations. Two layers decide how much compute a request gets: a reasoning layer (how many samples, when to stop) and a serving layer (batching, priority, KV capacity). Published work tunes one layer at a time.

## 2. Research question
Given that the value of one more sample is unknown and not concave (plurality voting), does the best stop or cancel threshold depend on the state of the serving system (queue length, KV load)? Does a joint policy beat the best separated policy by more than simulation noise?

## 3. Closest prior work
See `literature/inference_efficiency_notes.md`, sections 1 and 3, and `experiments/q3_joint_scheduling/Q3_JOINT_SCHEDULING_LITERATURE_AND_PROBE.md`.
- Stopping and allocation: Kalayci et al. 2510.01394, AdaBoN 2505.12050, Certaindex 2412.20993.
- Risk-controlled stopping is already published (Conformal Thinking 2602.03814, CES 2610.25212, LearnStop 2606.30852). Adaptive stopping alone is not open.
- Scheduling: Pascal 2602.11530, TRAIL 2410.01035, STAR 2510.13668. None models parallel samples, early termination of samples, or accuracy in the objective.
- Classical theory: anytime-algorithm schedules (Finkelstein et al., read as abstract only), redundancy queues, Lagrangian decomposition with non-convexity.

## 4. Defensible novelty
Weak. The literature notes find no joint formal model with both accuracy-versus-compute and serving contention. The simulations below show only classical effects. The only reasoning-specific idea left is the state-dependent stop threshold, which was not tested.

## 5. Proposed contribution (conditional)
A one-state analysis of the state-dependent stop threshold, then a simulator driven by measured latency curves. Continue only if the conditions in section 9 hold.

## 6. Existing empirical evidence (exploratory, simulation)
Data: stored answers of Qwen2.5-7B-Instruct on MATH-500 (500 questions, 24 samples each, cap 1024 tokens). The serving simulator uses assumed timings.
- Allocation probe: greedy marginal allocation under plurality voting stays near 0.729 held-out accuracy for 2 to 6 samples per question, while uniform allocation rises from 0.699 to 0.750. An observable margin-stopping rule reaches 0.763 at 3.8 samples per question. An oracle with per-question curves reaches 0.769. The headroom for smarter allocation is under 1 point on this data.
- Serving simulation (assumed step time 0.02 + 0.001 b seconds): under overload, first-come-first-served collapses because of deadline misses. Breadth-first priority removes most of the effect. This is the classical least-attained-service result.
- Two-request exact example: with a non-concave value, per-request optimization under a shared budget is strictly suboptimal. This is the standard duality gap. It is not new mathematics.
- Workload check: multi-sample lift is 3.2 to 8.1 points at n = 9 even on hard questions. The effect available to a joint policy is a fraction of that.

## 7. Negative and inconclusive findings
- The first allocation result was optimistic (winner's curse). It was replaced by a held-out evaluation.
- The simulator's first "accuracy collapse" was a deadline-miss effect, not lower reasoning quality. Accuracy among answered requests is a biased statistic.
- No separate-versus-joint gap beyond least-attained-service was found.
- The stop rule's interaction with serving policy (5.7 points under FIFO, 0.7 under priority) depends on assumed engine parameters.
- Finkelstein et al. (JAIR 2003) could not be read in full.

## 8. Experimental methodology (proposed)
- Measure decode step time against batch size and live KV tokens, prefill cost and its interference, preemption and recompute cost, and the KV capacity limit. These curves could come from vLLM metrics or from Mini-vLLM instrumentation. Mini-vLLM was not modified for this and has not been used for it.
- Rebuild the simulator on the measured curves. Use a harder workload chosen by MATH level before looking at outcomes.
- Compare joint and separated policies over plausible latency curves with multiple seeds.

## 9. Required remaining validation and abandon conditions
- Abandon if the best joint policy gains less than 2 percent over a well-tuned separated policy across plausible latency curves.
- Abandon if Finkelstein et al., Weitzman-style index policies or knapsack-bandit results already answer the separated-versus-joint question.
- Search for scheduling with parallel samples and early stopping, and for "queueing" with best-of-N, before any novelty claim.

## 10. Potential publication direction
Not yet defined. At best a short analysis note or a workshop paper if a state-dependent threshold result holds. See `PAPER_PLAN.md`.
