# IDENTIFY — Observability-Aware Actuator Error Estimation for Humanoid Locomotion under Uncertainty

**Disposition: alternative, not recommended as the headline.** No approved research direction or novelty claim.

## Problem statement
During contact-rich humanoid locomotion, motor degradation, effort-sensor calibration error, unknown contacts and disturbances can explain similar observations. Effort-only estimation can converge to the wrong physical interpretation with high confidence. The problem is determining which physical error parameters can be identified under noisy delayed observations and time-varying excitation.

## Research mechanism
For normalized effort $y=sg\phi+b+\epsilon$, physical gain $g$ and sensor scale $s$ are structurally aliased for fixed regressors when only their product is observed. An additional independent motion channel may distinguish them, conditional on dynamics and contact observability. For whitened local fault and nuisance sensitivities $\tilde J_f,\tilde J_n$, examine
$$I_f=\tilde J_f^\top(I-\tilde J_n\tilde J_n^\dagger)\tilde J_f.$$
Use scaled sensitivity singular values, phase-conditioned excitation and a causal multi-hypothesis filter to update identifiable directions while retaining uncertainty elsewhere. This projection is established mathematics, not itself a new algorithm.

## System architecture
~~~mermaid
flowchart LR
  E[Effort and encoder telemetry] --> R[Timestamp-aligned residuals]
  M[Proprioception and contact estimates] --> R
  R --> O[Observability and nuisance projection]
  O --> B[Mode-conditioned belief and uncertainty]
  B --> C[Fixed bounded correction law]
  C --> G[Humanoid]
  G --> E
  G --> M
~~~

## Experiment and refutation
Use existing simulator, matched onset physical gain and sensor-scale faults, same sensor histories and fixed corrective controller. Compare RLS, bias-aware classical observers, RSSM, and observability-aware alternatives. Report parameter error, discrimination time, calibration, coverage/width, healthy intervention and task loss. If classical observers suffice, gait-conditioned information adds no useful distinction, or better estimates do not improve task behavior, reject as headline.

See [error-estimation addendum](../archive/DECIDE_ERROR_ESTIMATION_20261205.md) and [consolidated prior-art review](../literature_review/CONSOLIDATED_NOVELTY_REVIEW.md). Claude's independent review rejects this as the primary contribution on current evidence. It remains a possible supporting analysis.
