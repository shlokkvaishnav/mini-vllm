# Q3: joint reasoning and serving optimisation (2026-12-11, private)

## Literature outside and inside LLM work (read levels stated)
| Work | Level read | Formulation | What it lacks for our problem |
|---|---|---|---|
| Kalayci, Raman, Dughmi 2510.01394 "Optimal Stopping vs Best-of-N" | ~36% verbatim (theorems 5, 6 and corollary 7 in the verbatim part) | Pandora's-box stopping, net payoff = best reward − c·T. Sequential stop/continue, UCB on the cap. | i.i.d. samples only, single request, no shared capacity, no cancellation, reward observed (not latent correctness). |
| Raman, Asi, Kale 2505.12050 AdaBoN | ~38% verbatim | Allocate BK samples across K prompts to maximise Σ E[max reward]. Two-stage, KDE, greedy on marginal gain. Only formal result is Prop 3.1: E[max{c, X_{1:n}}] is concave in n. | Shared budget is a count, not runtime capacity. No cancellation, no dependence, reward observed. Concavity is for max of rewards, not for voting. |
| Finkelstein, Markovitch, Rivlin JAIR 2003 (1106.5269) | abstract only (PDF unreadable) | Optimal schedules for anytime algorithms with performance profiles on a shared single processor. | Not read. Closest classical formulation. Must be read before any novelty claim. |
| Federgruen and Groenevelt (cited by AdaBoN, not read) | not read | Greedy is optimal for concave increasing gains. | — |
| Gardner thesis CMU-CS-17-112; Joshi et al. 1508.03599, 1510.04731; Anton et al. 2008.03478 (redundancy systems, search snippets only) | snippets | Replicate a job to d servers, cancel the rest on first completion. Redundancy helps for log-convex service times, can hurt for log-concave or under load. | The job finishes on the first completion. In reasoning the value comes from the content of several completions (votes), and later completions can change the decision. |
| Certaindex, Adaptive MCTS, SpecScale | partly verbatim (see LITERATURE_NOTES) | Heuristic early exit plus scheduler. No formal objective. | — |

Not yet searched: multi-armed-bandit with budget (knapsack bandits), fork-join (n,k) queues with content-dependent stopping, admission control with partial-credit utilities, Weitzman-style index policies with shared capacity.

## What would make this a different problem (candidate list, from the above)
1. **Non-concave value of samples under voting.** AdaBoN's greedy result needs concave gains (their Prop 3.1 is for max-of-rewards). Plurality-vote accuracy is not concave in n. See probe below.
2. **Content-dependent value.** The value of one more sample depends on the answers already seen (agreement), so the problem is sequential and partially observed. Latent correctness is inferred from agreement.
3. **Cost depends on outcome.** Wrong or hard samples run longer (probe below), so cancelling by elapsed length is a decision with a known direction.
4. **Shared GPU and KV capacity couple requests** through batch latency and memory, so the time at which a sample completes matters for the others. No paper I read models this.
5. **Dependence between samples** (Q1) changes the value of an additional sample.

Items 1 to 3 can be studied without serving hardware. Items 4 and 5 are where a serving contribution would be. I have no result for item 4.

## Exploratory probe (prep/q3_allocation_sim.py, output q3_allocation_sim_output_2026-12-11.txt)
Data: stored pools, 500 MATH-500 questions × 24 Qwen2.5-7B-Instruct answers (cap 1024 tokens, 9% of answers have no extractable answer). Value = plurality-vote accuracy with random tie break. G_q(n) estimated by subsampling answers (300 draws). Allocations chosen on one draw set and **evaluated on an independent draw set** (the first run was optimistic through winner's curse and was replaced).
Findings (one model, one dataset, answers only, count budget, no serving model):
- Marginal gain of the n-th sample is non-monotone: 1→2 gives +0.0006, 2→3 gives +0.026, then falls. 296 of 500 questions have concave curves (with MC noise). The curve is non-concave because a second sample cannot change a plurality.
- **Greedy one-step marginal allocation fails.** Held-out accuracy stays near 0.729 for budgets of 2 to 6 samples per question, while uniform allocation rises from 0.699 to 0.750. At budgets of 4 and 6, greedy is worse than uniform. This is a concrete counterexample to "greedy marginal allocation" under voting. Likely known in the non-concave allocation literature; I have not searched it.
- Exact DP using per-question curves (an oracle that knows G_q) reaches 0.769 held-out, saturating by about 3 samples per question.
- **An observable margin-stopping rule** (stop when the leading answer leads by m, cap 12) gives 0.763 at 3.8 samples per question, against 0.733 for uniform and 0.769 for the oracle. So on this dataset an observable rule recovers most of the oracle's gain. **The headroom for a smarter pure allocation is small here (under 1 accuracy point).**
- Cost coupling: within a question, wrong samples are 65 tokens longer than correct ones (95% CI over 209 questions: 46 to 86). Capped samples are 9% of samples, 17% of tokens, 0.5% accuracy. The cap makes the last number partly tautological.

## Assessment
- A formal objective with accuracy, latency and throughput is not a contribution by itself, as you said. The probe shows the pure allocation part has little headroom on this data and that known stopping rules already capture most of it. Any contribution must come from item 4 (serving coupling) or item 5 (dependence).
- A defensible first result would be an analytical counterexample where allocation-then-scheduling is strictly suboptimal because sample completion time changes value (deadline plus shared batch latency). I have not constructed it. I do not know if it holds.
- The direction is not abandoned. It is the least developed of the three and its strongest current argument is the headroom measurement above.

## Smallest falsification experiments
1. Build a discrete-event simulator with measured batch latency vs occupancy (needs real decode timings; none measured here) and show whether any joint policy beats allocation-then-schedule by a margin larger than simulation noise. If the best joint policy gains under 2% over a well-tuned separated policy across plausible latency curves, abandon.
2. Read Finkelstein et al. fully and Weitzman/bandit-with-knapsack results. If the separated-versus-joint question is answered there, abandon.

---
## Update 2026-12-11 (b): minimal serving simulation (prep/q3_serving_sim.py; output q3_serving_sim_output_2026-12-11.txt)
Correction of scope: the earlier allocation probe had no shared serving resource, so it could not test the central question. This simulation adds one engine with continuous batching and a concurrency cap.
**ASSUMED, not measured:** step time τ(b) = 0.02 + 0.001·b seconds, cap 32 concurrent trajectories, 60 s deadline, 4 sampled trajectories per request, Poisson arrivals. **From data:** trajectory lengths (mean about 680 tokens, 1024 cap) and answers from the stored pools (Qwen2.5-7B, MATH-500). Value = plurality-vote correctness at the deadline, no completed trajectory = wrong. Capacity with these numbers is about 0.25 requests/s, so 0.30 and 0.45 are overload.
Three mechanisms toggled independently: **stop** (reasoning layer cancels a request's trajectories at vote margin 2), **prio** (engine gives slots to requests with fewer launched trajectories first, breadth first), **ddl** (engine drops work for requests past their deadline).
Accuracy at the deadline (mean of 4 seeds; sd about 0.01 to 0.12):
| rate | FIFO | FIFO+stop | FIFO+ddl | prio | prio+stop | prio+stop+ddl |
|---|---|---|---|---|---|---|
| 0.10 | 0.729 | 0.729 | 0.729 | 0.729 | 0.729 | 0.729 |
| 0.20 | 0.728 | 0.728 | 0.728 | 0.730 | 0.728 | 0.729 |
| 0.30 | 0.297 | 0.354 | 0.650 | 0.713 | 0.720 | 0.719 |
| 0.45 | 0.069 | 0.075 | 0.349 | 0.696 | 0.707 | 0.705 |
Reading, narrowly:
- Under overload the serving policy dominates. First-come-first-served collapses (0.07 at 0.45 req/s). Breadth-first priority keeps accuracy near the single-sample level (0.70).
- The reasoning-layer stop rule's value depends on the serving policy: at 0.30 it adds 5.7 points under FIFO but 0.7 under prio (inside noise). So the two layers interact, and a stop rule tuned in isolation (as in the stopping literature) does not carry over.
- Token use: stop saves about 5% to 15% tokens; deadline awareness saves up to 37% at 0.45 under FIFO.
- This is the known effect of least-attained-service scheduling under overload. I have no evidence that it is new. Certaindex already does gang scheduling and approximate SJF, per its text.
- On this workload there is little to gain from allocating extra samples: first-sample accuracy is 0.70 and four samples give 0.73, so the total available lift is about 3 points. Interaction effects can only be a fraction of that. A workload with more mid-range questions (harder benchmark, weaker model) is needed before the value-aware allocation question can be tested at all.
Assessment now: Q3 has no demonstrated separate-versus-joint gap beyond the classical scheduling effect. The interaction in the stop-rule row is the only reasoning-specific finding, and it rests on assumed engine parameters. It is not enough for a proposal. The direction stays alive only if (1) a harder workload shows sizeable value from extra samples, and (2) a value-aware priority beats breadth-first priority by more than noise under measured engine latency curves.

---
## Update 2026-12-11 (b): accounting fix, minimal analytical example, harder workload (prep/q3_serving_sim.py v2, q3_two_request_example.py)
**Accounting.** The simulator now reports, over ALL arriving requests: answered_correct, answered_incorrect, no_answer:never_started, no_answer:started_unfinished (deadline miss). acc_all = answered_correct; acc_answered is the accuracy among requests that got an answer. Output: `prep/q3_serving_sim_output_v2_2026-12-11.txt`. The earlier "accuracy collapse" was a deadline-miss effect, not reduced reasoning quality: at 0.45 req/s with FIFO, acc_answered is 0.758 (same as light load, 0.729) while 90.8% of requests have no answer (started_unfinished). Priority scheduling turns most of those into answers. Accuracy among completed requests is a biased statistic under overload (it selects easy, short requests), so I do not use it as a quality measure.
**What remains after least-attained-service (LAS).** At 0.30 req/s, with priority on: stop rule on or off changes acc_all by 0.0 to +0.8 points and cuts tokens per request by 1% to 13% (0.30: 2261 to 1969 with priority; 2261 to 2139 without). So in this workload the dominant effect is the serving policy (LAS), and the reasoning-layer stop rule mostly saves compute. Deadline-aware cancellation (ddl) matters under FIFO (0.297 to 0.650 at 0.30 req/s) and almost not under priority. I did not find an interaction beyond LAS in this simulator. Open items below.
**Smallest analytical example (exact enumeration).** Two identical requests, S = 4 shared sample-slots, plurality-style value V(0..4) = 0, .60, .60, .75, .75 (second sample adds nothing; third adds 0.15). Joint optimum 1.35 at the asymmetric split (3,1). No uniform price decentralises it: below 0.075 each request demands 3 (total 6 > 4), above it each demands 1 (total 2, value 1.20 < 1.35). Only at the knife-edge price do requests tie between 1 and 3, and only a coordinator can break the symmetry. Reading: with non-concave V, independent per-request optimisation under a shared budget is strictly suboptimal for symmetric price-taking decisions. This is the standard non-convexity / indivisibility failure of Lagrangian decomposition (duality gap in a knapsack-type allocation) and is covered by classical resource-allocation theory. Reasoning-specific content is only the shape of V: plurality voting is non-concave in n, marginal value is not known a priori, and cost is variable length. With concave V and a load externality (second example), the loss exists without a price and a Pigouvian per-sample price removes it. **Not novel as mathematics.** Whether the reasoning setting adds something (unknown V, stochastic lengths, early stopping as an option) is not shown.
**Harder workload (pre-specified by MATH level, not outcome).** Plurality accuracy from the stored pools (24 draws per question, question as unit): all 500: n=1 0.699, n=3 0.723, n=9 0.759. Level >= 4 (262): 0.568, 0.600, 0.649. Level 5 (134): 0.453, 0.481, 0.526. Multi-sample lift is 3.2 to 8.1 points at n=9. Still modest. The simulator run on level >= 4 gives the same qualitative table (priority is most of the effect).
**Latency curves needed to validate the simulator** (not measured; my tau(b) = 0.02 + 0.001 b is an assumption): decode step time versus batch size b and total live KV tokens, per model; prefill cost per prompt token and its interference with decode; preemption/swap and recompute cost when KV is full; the point where KV capacity, not compute, limits the batch. These can be obtained from vLLM metrics or from Mini-vLLM instrumentation. I have not modified Mini-vLLM.
**Remaining honest status.** Q3 is alive but its simulation-level finding (priority > stop rule) is classical. The open scientific question is narrower: given a request's marginal value is unknown and non-concave, does the optimal stop/cancel threshold depend on queue length (state)? A one-state example can answer that and needs no further data.
