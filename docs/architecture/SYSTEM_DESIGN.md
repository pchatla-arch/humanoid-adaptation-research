# DECIDE — full system design and experimental evidence

**Research review / implementation branch.** No approved conference novelty, new G1 results, real-robot evidence or safety guarantee. Original coursework remains frozen. See [runbook](../../experiments/g1/RUNBOOK.md) and [review decision](../research_decisions/0001_REVIEW_AND_HOLD.md).

## Research problem
Select and execute a useful corrective whole-body intervention for a frozen locomotion policy despite incomplete and ambiguous physical information. Exact actuator identification may not be necessary, and waiting may reduce the recovery opportunities available to a finite intervention bank. The candidate contribution is decision sufficiency within an empirically determined, controller-specific recovery window. The premise is not yet demonstrated beyond classical methods; counterfactual learning, robust regret and active diagnosis are prior art.

## Runtime architecture

![Rendered runtime architecture](../../figures/system_architecture.svg)

| Layer | Interface / timing | Status |
|---|---|---|
| Frozen PPO | Nominal joint targets; 50 Hz | Existing upstream |
| Command and correction | c scales policy motion; requested offset amplitude ±0.20 rad and slew 2 rad/s; final control clip | Diagnostic implementation |
| Plant | G1, 20 ms control tick, nominal ten 2 ms physics substeps | Existing; smoke verify |
| Telemetry | Captured source-aligned leg effort, position, velocity; declared noise, age, loss; in-order release | Existing, with new scheduled scale |
| RLS/RSSM | Causal observations and applied commands; no injected fault labels | Existing |
| Whole-body critic | Action-conditioned finite-horizon cost and predicted absolute failure risk | Proposed only |
| Supervisor | Select bounded w,c; target 10 Hz | Proposed only |

## Fault and measurement design

![Rendered fault pathways](../../figures/fault_channels.svg)

For the unsaturated pure proportional model, $\tau=gK_p(u-q)$ and $y=s\tau+b+\epsilon$. The effort-only regressor identifies apparent product $sg$, not physical gain in general. The diagnostic changes physical stiffness or leg effort measurement at matched onset, without changing the underlying policy. Sensor corruption is applied before additive noise. Motion observations may resolve ambiguity; this is not guaranteed. All scheduled interventions know onset and are explicitly privileged diagnostics, not a deployed controller.

Actions: $w=0,.25,.5,.75,1$ at full original command, plus $(w,c)=(0,.5),(0,0)$. Correction is scaled RLS inverse and uses existing bounds. Reference methods: none, direct RLS, heuristic, analytical alias minimax, RSSM cautious CE, privileged known-gain oracle. Optional adapted PPOs are separate checkpoints. The original command is always used in scoring, not the derated policy command.

## Proposed research algorithm after gate

Let $h_t$ be causal observation history, $z$ plausible augmented physical state and fault mode, $a=(w,c)$ bounded intervention, and $J_z(h_t,a)$ expected future original-command cost under a defined action block and common continuation. With calibrated simultaneous upper estimates $U_z$ of the cost differences, consider

$$
D_t(a)=\max_{z\in\mathcal Z(h_t)}\max_{a'} U_z(h_t,a,a').
$$

A decision-sufficient action has $D_t(a)\leq\eta$ and separately acceptable predicted absolute failure risk. The bounds are conditional on coverage and model assumptions, not safety guarantees. If none qualifies, explicitly log infeasibility and compare least-risk feasible actions. Training would use paired branches from cloned training-only simulator state, queue and RNG, with causal histories as network inputs. Compare absolute-cost and paired-effect learners on identical data and capacity. Do not claim paired counterfactual learning itself as novel.

## Experiment infrastructure

![Rendered pipeline](../../figures/experiment_pipeline.svg)

- Smoke: 3 families x 5 arms x 2 = 30 rollouts.
- Screen: 5 x (7 scheduled + 6 references) x 8 = 520 rollouts; optional adapted PPO adds 80.
- Timing: 5 x (7 scheduled x 5 delays + 6 references) x 8 = 1,640 rollouts; only if screen supports a research problem.
- Independent validation and critic are not implemented as a registered test in v1. All current diagnostic runs are development.

Primary score: capped squared planar-velocity error against original command, after onset, with 4 charged at and after failure. Report failure counts and nonfinite separately. For zero-delay diagnostic, headroom is best globally fixed action cost minus per-family minimum cost (equal family weights). It is optimistic in-sample selection, not a deployed policy. See [analysis code](../../experiments/g1/analyze_gate.py). Decision-relevant action ranking and timing must be supported by meaningful differences in task performance, not merely intervention magnitude.

## Actual historical evidence

The following plots come from 1,368 original episode rows in 171 cells, declared telemetry, n=8 per cell, pinned at upstream 485de800. See [raw historical data and source provenance](../../results/historical/README.md) and [all-cell summary](../../results/historical/summary.csv). Adapted PPO checkpoints differ. Old test split is not fresh independent evidence for DECIDE.

![Historical development failures](../../figures/historical_dev_falls.svg)

![Historical held-out tracking loss](../../figures/historical_test_loss.svg)

![Historical healthy offset](../../figures/historical_healthy_offset.svg)

Existing RLS inverse, cautious CE and adapted PPO have strong performance. At gain .55, old test RLS loss .0401 versus RSSM rollout .0610, both 0/8 terminations. No claim of new DECIDE success. The original gain_abs_error field is not RSSM accuracy; new traces label RLS apparent gain and evaluation truth separately. Historical offset measures correction, not damage.

## Acceptance and ownership
Claude reviews smoke semantics, actual JAX integration and output manifest. Prasuna approves experiment scope and ceiling. ChatGPT independently audits raw episode rows and trace loss, reviews action ranking and timing evidence, and reports negative outcomes. If strong simple comparators have no meaningful headroom, or causal observations cannot recover a useful allocation signal, stop. No timing effect refutes the timing hypothesis. No new dataset, paid launch or full learned critic is authorized by this branch.
