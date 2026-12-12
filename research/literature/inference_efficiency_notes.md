# Literature notes: inference efficiency (KV eviction, stopping, scheduling, optimized-inference reliability)

Provenance: extracted without edits from the private literature notes of 2026-12-11 (session 2) that were kept in the CMU preparation workspace. The workspace was removed on 2026-12-12 after its material moved to the owning repositories. Reading levels and the rule about (S) claims apply. Nothing here is a novelty claim.

## Reading limits (read first)
- The fetch tool gave verbatim text for about 40k characters per call. Later parts were model summaries.
- Several readers re-fetched with offsets. Coverage differs per paper and is stated below.
- Not read at all: Platanios–Blum–Mitchell UAI 2014 (not found); Platanios et al. 1705.07086 body (PDF binary); Li et al. SIGMOD 2020 (PDF binary); Aumüller–Ceccarello 1907.07387 body; PQR-Search (2611.07579) theorems; 2609.26621 body.
- Rule: a claim marked (S) comes from a summary. Do not use (S) claims for a novelty decision.
- No venue was confirmed on most pages. Venues in my earlier notes are unverified.
- Several papers have internal contradictions. Table values were not always reproducible (see per-area notes).


## 1. Stopping and adaptive compute (what is known)
- Dynasor/Certaindex 2412.20993: probe-in-the-middle stop; Lemma 1–2 bound the stop test only; assumes a stationary answer distribution. "3.3x" is a sustainable-rate figure, not tokens/s.
- Latency-aware best-of-N 2611.07453: simulation; closed-form expected improvement; real serving not modelled.
- Constrained allocation 2604.14853: cost = number of samples; headline comparison not cost-matched (2.73 vs 2.00).
- Consequence-aware 2606.04402: abstract tier cost; Acc column contradicts text.
- Early-exit probes: 2603.05488, 2504.05419, 2606.13603 (predictive, no mechanism, no guarantee). 2604.06613: Proposition 1 arithmetic is wrong (Hoeffding at N=8 gives about 26%, not 91%).
- Risk control is NOT open: Conformal Thinking 2602.03814 (finite-sample, marginal, calibration-shift fragile), CES e-process 2610.25212 (anytime-valid, signal-level only), LearnStop 2606.30852 (Learn-then-Test; 18 of 44 cross-task pairs exceed target), Certified Self-Consistency 2510.17472 and CITE 2605.05873 (guarantee agreement with the model mode, not truth; i.i.d. rollouts).
- Still open (from these reads): guarantees under serving constraints; dependent samples; sequential scaffolds; a mechanism for why answers settle; a link from settling to correctness.
- Consequence for the user's request: the adaptive-stopping simulation is known work. Plain agreement with the earlier user statement.

## 2. KV eviction on reasoning (what is known)
- Eviction loss is mostly non-terminating generations (EpiKV 2606.26472, MATH-500, K=1024: cap hits explain excess error).
- VaSE 2606.03928 hypothesises large-Range value states cause loops. EpiKV (E.3) found protecting them changes neither loops nor accuracy. The two disagree.
- AvoKV-E 2610.03007: single-token oracle damage AUROC 0.901; never tied to termination.
- KV-Rescue 2608.15797: degeneration proxy 13.4% to 2.8% with a full-context helper.
- No paper gives a mechanism for eviction-induced loops. No paper tests set-level chosen-vs-random eviction against termination. Prefix sharing is untested everywhere.
- Table inconsistencies: 2605.09490 (Tables 2 vs 3; Eq. 4), CapKV 2604.25975 (Table 4 averages).

## 3. Scheduling for reasoning workloads
- Pascal 2602.11530, TRAIL 2410.01035, 2508.06133 (offline, known lengths, NP-hard), STAR 2510.13668 (NOT "ARES"; ARES id still unverified), tail-aware 2606.18431, TIE 2604.00499.
- None models parallel sampling, early termination of samples, or accuracy as an objective. All treat latency or throughput.
- Gap: scheduling when each request is a set of n samples that may stop early, with accuracy in the objective. Not yet checked against any paper that does this. Search for it before any claim.

## 4. Interactions and reliability of optimized inference
- Yuan et al. 2506.09501: greedy output depends on GPU count, type, batch size. BF16 Std@Acc 9.15% on AIME24 (30 problems). No theory.
- 2609.25624: per-token flip model p = (1/2) E[P(g < |D|)], independence assumed; calibrated after observation, median ratio 1.5. One optimization rule at a time.
- 2609.31796: flips concentrate where text diverged (12.9% vs 0.15%).
- 2605.19537: engine defaults move scores up to 16.6 points; one factor at a time; FP16 only.
- 2511.20621 DiFR: detection by shared-seed replay; speculative decoding not evaluated.
- Thinking Machines blog: batch-size dependence is the cause. Single runs.
- 2510.18672: each optimization separately. 2504.04823: mostly one axis.
- Open: joint effects of several optimizations; a predictive law for first flip and for ANSWER change over long chains; path versus answer-distribution distinction (only partly separated in 2609.31796).


## Addendum 2026-12-11: scheduling and KV papers (fetched via subagent; ~40k verbatim chars per page, rest summary; PDFs unreadable, HTML used)
- **Certaindex 2412.20993** (verbatim to 40k/134k): early exit by answer consistency probes; theory assumes next-token distributions converge to a stationary distribution (conditional guarantee); inter-program scheduling (gang, approx. SJF, finish-time fairness) optimises latency/fairness only. Own limitation: "Thresholding-based allocation is not strictly optimal." Integration with PD disaggregation and chunked prefill not explored (summary).
- **Adaptive Parallel MCTS 2604.00510** (verbatim to 40k/75k): heuristic parallelism-degree score S = log(1+Δt) + β·I(ρ>τ); no formal objective, no marginal-benefit model; metrics p99 latency, throughput; accuracy "kept".
- **SpecScale 2609.39334** (verbatim to 40k/83k): speculative beam search serving; early pruning when a candidate cannot enter final top-k; no formal objective or theorem; "equivalent to independent samples" asserted, not proved.
- **KV-Rescue 2608.15797**: names two runaway modes (repetition loop, incoherent). Detector by windowed entropy / gzip ratio. No restore-entries test, no random-vs-chosen eviction test. Table 2: 7B, B=64, eviction-only 52.8% (13.4% degenerate) vs 82.2% with interleave+early exit.
- **AvoKV-E 2610.03007**: loops are motivation only; hand-built risk score (read pressure, key redundancy, value norm); no random baseline, no restore test; two models, two math sets. Cap-hits (non-termination) at B=512: R-KV 78, AvoKV-E 55 of 500.
- **Net for gap A (scheduling):** across these, a joint formal model of accuracy-vs-compute and serving contention is absent; the work is heuristic. This rests on one search plus these reads. Not a novelty claim. Still to search: "queueing" + "best-of-N", "admission control for reasoning", "optimal stopping + batch serving".
- **Net for gap B (KV loops):** mechanism still open. Interventions that would discriminate (restore subset; random eviction matched on budget; probe termination decision state) are not reported in any paper read.


## Verification still needed (items about this area, copied without edits)
- ARES paper identity.
- A direct search for scheduling with parallel samples and early stopping.
