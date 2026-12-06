# Proposed DECIDE feasibility gate — not authorized to run

## Purpose
Establish whether an intervention decision problem remains after strong fixed/classical controls, and whether delay matters. Existing G1 frozen nominal PPO (upstream checkpoint and environment pinned in manifest). Use training/development only for gate, no old test tuning.

## Candidate protocol to review
- Healthy, onset-matched physical gain and effort scale at 0.70 and 0.55; additional scale 0.40 and deeper physical gain severity only after plausibility and exact severity are agreed. Match reset keys, onset, command and sensor random draws. Static 0.80 nuisance is historical, not a matched case.
- Seven distinct actions proposed: inverse weights 0, .25, .5, .75, 1 with full motion command, and zero-compensation command scales .5 and 0. Define continuation, compensation and slew bounds, and feasibility in manifest.
- Delays 0/2/5/10/20 control ticks (20 ms existing tick); keep same exogenous draws, log pre-intervention failure, never discard failed runs. 8 paired scenarios per cell as a proposed development screen. Five core families x seven actions x five delays = 175 cells; adding both stretch families yields 245, before reference baselines. Runtime not verified.
- Strong comparators: direct RLS inverse, cautious CE, heuristic gate, alias minimax, fixed fractions, frequency-matched allocation, fine-tuned/history PPO and known-mode bounded reference. Compare against original requested velocity even under derating.
- Required evidence: all episode losses including failure charge, fall counts, original-command tracking, healthy correction magnitude (not equated with physical damage), time to useful decision, actual recovery, observed action ranking and uncertainty. Raw traces, immutable manifest, code/checkpoint hashes, paired IDs.
- If no meaningful headroom over simple fixed/classical controls or no causal allocation signal, stop. If timing has no measurable effect, withdraw timing claim. Freeze practical thresholds and separate hypotheses before launching; see Claude's review for proposed margins. No global recoverability or safety claims from a finite action bank.
- If gate passes, fresh registered evaluation with 32–64 paired episodes/cell and independent seeds as feasible. Learned critic only after separately approved evidence and design; not claimed by Dec 7.

No execution performed in this repository. No new data, hardware or paid compute needed to review this specification.
