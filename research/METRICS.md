# Metric definitions and evidence labels

Status: proposed definitions. Register them in a SPEC before any data. No experiment uses them yet.

## 1. Correct-answer throughput (CAT)
Fix a GPU type and count, a model, an engine version, a memory limit and an arrival trace. Choose a measurement window `[t0, t1]` after a warm-up. Choose a drain period `D` after `t1`.

A request **counts as correct** if all four conditions hold:
1. It arrives in `[t0, t1]`.
2. It emits its stop token before the generation cap `L` and before the request deadline `T_dl` (if the study uses a deadline). The clock starts at arrival.
3. The frozen answer extractor finds an answer.
4. The answer equals the reference.

`CAT = (number of requests that count as correct) / (t1 - t0) / (number of GPUs)`. Unit: correct answers per second per GPU.

Requests that do **not** count, each also reported as its own rate over offered requests:
| Outcome | Rule | Report |
|---|---|---|
| Incorrect | Finished in time, extractor ran, answer differs. | Rate |
| Truncated | Reached cap `L` without a stop token. Treated as incorrect in the primary metric. A lenient variant that extracts from truncated text is secondary and reported apart. | Rate, mean blocks held, block-seconds held |
| Timed out | Passed `T_dl` before finishing. Say in the SPEC whether the server aborts the request at `T_dl` (frees memory) or lets it run (holds memory). This is a factor, not a detail. | Rate, abort policy |
| Unfinished | Arrived in the window and still running at `t1 + D`. Right-censored. Counts as not correct. Report the fraction. If the fraction exceeds 1%, extend `D` or call the run overloaded. | Rate |
| Rejected | Refused at admission, if the server has an admission limit. | Rate |
| Preempted | A preempted request that later finishes counts once. Its latency includes the lost time. | Preemption count |

Rules:
- The denominator of every rate is the offered requests in the window. A run is valid only if offered load is the same across arms. Open loop means arrivals do not depend on completions.
- Report CAT with an interval from a bootstrap over prompts (the prompt is the unit) and over seeds.
- Report tokens per second beside CAT, never instead of it.
- Never write "goodput" without a prefix. Use CAT, or "SLO attainment" for latency-only targets.

Variants:
- **CAT-D:** CAT with a deadline `T_dl` (deadline attainment among correct answers).
- **Occupancy waste:** block-seconds held by requests that do not count as correct, divided by all block-seconds held. This links length inflation to capacity.

## 2. Memory: logical compression versus physical savings
Three quantities, kept apart in every table:
| Quantity | Meaning | How measured |
|---|---|---|
| Logical cached tokens | Tokens the policy keeps per request. A policy parameter. | Engine counter |
| Allocated physical blocks | Blocks the engine holds per request. Partly live blocks count in full. | Block manager counter |
| Achieved capacity | Largest concurrency that runs without preemption, or the peak concurrency seen at a fixed load. | Run measurement |

A saving is **physical** only if allocated blocks fall (or achieved capacity rises) by a measured amount. A policy that lowers logical tokens but leaves partly live blocks allocated gives logical compression with little or no physical saving. Report the ratio `allocated / (live tokens / block size)` as the fragmentation factor.

## 3. Evidence labels
Tag every number in a table or a paper with one label.
| Label | Meaning |
|---|---|
| **M** | Measured on a real engine run on stated hardware. |
| **S** | Simulated. Inputs come from M numbers. The simulator validation error is reported. |
| **A** | Assumed or analytic. No measurement behind it. |
| **R** | Reported by another paper. Not reproduced here. |
| **P** | Offline proxy computed from measured per-request records (for example KV-token-steps). It assumes a regime (memory bound, saturated) and is not a serving measurement. |
A claim about serving behaviour needs label M for at least the load points that decide the conclusion. S may fill in other load points only when the validation error is below the effect size. The existing Q3 numbers are label A or S with assumed inputs.
