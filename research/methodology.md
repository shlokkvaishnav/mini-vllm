# Methodology standards

Apply to every study here. Register each SPEC before data.

1. **Question and hypotheses** with a rule that would reject each.
2. **Variables.** Independent: policy, budget, cap, offered load, model. Dependent: accuracy, termination (censored), length, correct-answer throughput, latency percentiles, preemptions. Controlled: prompts, decoding settings, extraction rule, engine and kernel versions, hardware.
3. **Metric definition.** Correct-answer throughput counts a request only if it ends before the cap and the answer is correct. State the arrival process, the horizon and the warm-up.
4. **Termination is censored.** Treat a cap hit as "unfinished at cap". Do not call it a loop. Measure repetition separately.
5. **Baselines.** Full cache at the same load. A random-eviction control at the same budget.
6. **Seeds.** Termination depends strongly on the seed (pilot: 2 of 5 seeds for one prompt). Use at least 3 seeds. Fix them in advance.
7. **Unit and uncertainty.** The prompt is the unit. Use a prompt-clustered bootstrap. Use paired comparisons. Correct a declared family with Holm.
8. **Engine comparability.** Do not compare numbers across engines or kernels. Report versions. Use the same engine for all arms of one contrast.
9. **Simulation.** A simulator needs measured inputs (engine cost curves) and validation against real runs. Report the validation error. Do not report simulated numbers as measured.
10. **Held-out.** Choose any threshold on a calibration split.
11. **Ablations and failure cases.** Read at least 30 cap-hit generations per policy family and classify them.
12. **Interpretation rule.** State in advance what counts as positive, negative and inconclusive.
13. **Reproducibility.** Record code hash, SPEC hash, model revision, seeds, engine versions and environment lock for every result. Freeze analysis scripts by hash before outcomes.
14. **Registered text is not edited.** Add a dated addendum.
