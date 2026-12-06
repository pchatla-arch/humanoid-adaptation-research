# Humanoid Adaptation Research

Decision-making under uncertainty and adaptive humanoid locomotion. This is an independent research workspace, not an official project of any robot manufacturer.

**Status (December 5, 2026 Pacific): research review complete for initial proposals; implementation of the new method is on HOLD pending owner decision and a decisive feasibility gate.** No verified novelty, conference acceptance, new experimental result, or safety guarantee is claimed here.

## Research objective

Preserve the execution of a frozen deep reinforcement learning locomotion policy when actuator dynamics are uncertain, changing, or ambiguous. Determine whether the available information is sufficient to choose a useful corrective action before recovery opportunities diminish.

| Candidate | Research question | Current disposition |
|---|---|---|
| [IDENTIFY](docs/proposals/IDENTIFY.md) | Can physical errors be separated from measurement and contact uncertainty? | Not recommended as headline after independent review |
| [DECIDE](docs/proposals/DECIDE.md) | Can bounded intervention improve whole-body locomotion despite imperfect identification? | Preferred candidate, revise/hold pending feasibility gate |

## Start here

1. [Consolidated novelty review](docs/literature_review/CONSOLIDATED_NOVELTY_REVIEW.md) — closest prior art and falsifiable remaining hypothesis.
2. [Claude's independent assessment](docs/independent_reviews/CLAUDE_REVIEW_20261205.md) — verdict and proposed decisive gate.
3. [Joint decision record](docs/research_decisions/0001_REVIEW_AND_HOLD.md) — current controlling scope; proposed gate not yet approved.
4. [Existing evidence audit](docs/independent_reviews/EXISTING_EVIDENCE_AUDIT.md) — historical G1 simulation rows independently aggregated; not new-repo experimental results.
5. [Experimental specification](experiments/GATE_SPECIFICATION.md) — draft for owner review, not a run command.
6. [Provenance](docs/PROVENANCE.md) — pinned upstream files and review records.

## Collaboration and reproducibility

See [AGENTS.md](AGENTS.md) for review and experiment rules. Public repository: do not publish credentials, employer material, restricted data or unpublished third-party artifacts. No additional dataset or paid compute is authorized by repository initialization. Existing coursework stays in [anticipatory-balance](https://github.com/pchatla-arch/anticipatory-balance). Historical planning documents under docs/archive/ are retained for provenance, not current instructions. All new runs must have a frozen manifest, immutable outputs and independent numerical verification.

The analytical script and legacy comparator module are imported research prototypes, not a standalone humanoid simulator. Full integration and new results are pending. Licensing for the new repository is deferred to the owner; no new license is asserted.

## Feasibility implementation (review branch only)

- [Rendered full system design and historical plots](docs/architecture/SYSTEM_DESIGN.md)
- [Execution runbook](experiments/g1/RUNBOOK.md)
- [Imported historical raw data and provenance](results/historical/README.md)

Code and rendered historical evidence prepared. New G1 integration and experimental results pending. Main branch remains HOLD pending owner review.
