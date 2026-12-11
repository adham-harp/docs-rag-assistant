# docs-rag-assistant - agent rules

RAG question answering over documents, served by FastAPI, with a measured evaluation.

## Scope (hard rule)
- Work ONLY inside this folder. Never read, write or run anything outside it.
- Never touch other projects, the user's private repos or the rest of the D: drive.

## Git rules
- Commit locally only. NEVER push, open PRs or merge: the owner does that himself.
- Commit author: Adham Harp <Adhamharp994@gmail.com> (already set in this repo's local config).
- NEVER add Claude as co-author or contributor: no `Co-Authored-By`, no "Generated with Claude", no session links.
- Small, meaningful commits with conventional messages (feat:, fix:, test:, docs:, ci:).

## Honesty rules
- README claims must be true: only describe features that exist and are tested.
- No fake demo links, screenshots, benchmarks or metrics. Measure, then write.
- Never put real secrets in the repo. Use `.env.example` only.

## Model roles
- Planning, plan review, code review, security review, and judging: Opus.
- Implementation and tests: Sonnet.
- Reading and searching files: Haiku.

## Daily loop
1. Read `docs/PLAN.md` and the latest file in `docs/reports/`.
2. Do today's tasks from the plan (see "Daily schedule" in the plan).
3. Run tests and linters. Fix failures before moving on.
4. Review the day's diff with a separate reviewer agent (Opus). Save findings to `docs/reviews/YYYY-MM-DD.md`.
5. Write the daily report to `docs/reports/YYYY-MM-DD.md`: done, not done, problems, next steps.
6. Commit locally.

## Extra rules
- Use only documents that are free to redistribute (own or open-license). Record the source and license in `data/README.md`.
- Every quality claim needs a number from `eval/` that anyone can re-run.
