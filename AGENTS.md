# Research collaboration rules

- Read README.md and docs/research_decisions/0001_REVIEW_AND_HOLD.md first. Current state is HOLD pending owner approval; archive files do not authorize experiments.
- Use GitHub issues and PRs for independent review, with reproducible evidence and explicit disagreement. Owner selects research direction and authorizes any run or scope change.
- Preserve historical coursework; do not change upstream frozen controllers/results without explicit instruction.
- No paid compute, external data collection or architecture pivot before approval. Never store tokens, secrets, employer-specific data or restricted materials in this public repository.
- Use independent branches and review before integrating methods. Clearly label proposed, synthetic analytical, exploratory simulation, held-out simulation, and hardware evidence. Never invent results or claim novelty from known component combinations.
- For approved runs: pre-register scenario IDs, code/checkpoint hashes, estimator inputs, bounds, horizon, budgets, analysis criteria; dry-run; keep results immutable; independently reproduce metrics and generate figures from data.
- User-controlled compute and experimental decisions remain with the owner. No automatic background execution is configured.
