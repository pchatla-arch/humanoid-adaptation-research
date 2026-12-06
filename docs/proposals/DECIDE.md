# DECIDE — Decision-Centric Adaptive Execution for Humanoid Locomotion under Actuator Uncertainty

**Disposition: preferred candidate, revise / HOLD.** Not an approved conference contribution.

## Problem statement
A trained locomotion policy is deployed with uncertain actuator dynamics and potentially corrupted or delayed telemetry. Physical errors may not be identifiable before useful recovery actions become unavailable. Compensation can improve tracking under physical faults but unnecessarily perturb healthy actuators under sensor faults. The problem is selecting bounded whole-body interventions from incomplete causal observations while preserving original commanded motion and limiting failure risk, without retraining the frozen policy.

## Candidate scientific contribution
Measure and exploit decision sufficiency within an empirically determined, controller-specific recovery window: determine when available evidence permits a low-regret, low-predicted-risk intervention despite unresolved identification, and when the intervention bank cannot recover useful locomotion. A regime map plus selection rule is the conditional claim, not a new general RL algorithm.

For causal history $h$, plausible augmented state $z$ and candidate action $a$ define finite-horizon original-command cost $J_z(h,a)$ with a fixed continuation. A candidate action is decision-sufficient if calibrated upper regret
$$D(a)=\max_{z\in\mathcal Z(h)}\max_{a'}U_z(a,a')$$
is at most $\eta$ and separately calibrated predicted absolute fall risk over plausible states is at most $\rho$. Bounds are conditional on coverage and assumptions; no safety guarantee. If none qualifies, record infeasibility and assess least-risk feasible alternatives including command derating. A fixed baseline is not automatically safe.

## Architecture (proposed, not implemented here)
~~~mermaid
flowchart LR
  C[Original task command] --> P[Frozen PPO policy]
  P --> N[Nominal joint targets]
  N --> A[Bounded adapter]
  A --> G[Humanoid dynamics]
  G --> O[Causal proprioception and telemetry]
  O --> P
  O --> B[Existing estimator / belief]
  B --> Q[Action consequence and recovery assessment]
  O --> Q
  N --> Q
  Q --> D[Select correction and optional derating]
  D --> A
  D --> P
~~~

## Novelty boundary
Paired action-effect learning, action gaps, robust regret, active diagnosis and counterfactual adapter auditing are established prior art. The closest papers and verification limitations are listed in the [consolidated review](../literature_review/CONSOLIDATED_NOVELTY_REVIEW.md). Do not claim the earlier paired critic formulation as a new algorithm. Keep the estimator fixed to isolate the decision rule. A learned whole-body critic is future research if the gate justifies it; Claude assesses honest validation by Dec 7 as infeasible.

## Decisive experiment
Use existing G1/checkpoint and onset-matched gain/measurement faults. Compare feasible fixed interventions, strongest classical and robust PPO alternatives, known-mode reference, and delayed recovery. Establish action-ranking changes in locomotion loss/falls, genuine headroom over simple baselines, observable allocation signal and a meaningful cost of waiting. If no such evidence, stop. See [gate specification](../../experiments/GATE_SPECIFICATION.md) and [review decision](../research_decisions/0001_REVIEW_AND_HOLD.md).
