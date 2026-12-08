# SpecForge engineering rules

Read PROJECT_STATE.md, ROADMAP.md, the relevant research notes and existing code before editing. Work only on the user-authorized phase. Preserve working behavior and stop at its validation gate.

- Run relevant tests, investigate failures, and record actual results, commands, environment, checkpoints and limitations in PROJECT_STATE.md and CHANGELOG.md. Never weaken a test to conceal a failure.
- Use local compute, pinned artifacts and explicit seeds. Obtain approval before destructive operations, unusually large downloads or paid services.
- Implement decoding independently over pretrained model forward passes. Keep dependencies and interfaces small. Pin checkpoint revisions, dataset identities, dependency versions and backend/precision for every reported experiment.
- Preserve target sampling semantics, including processor order, EOS, token budgets and cache rollback. Gate timing claims on correctness. Separate algorithm reproduction, scaled-down evaluation and original extensions.
- Use measured memory budgets. Record failures and negative results. Keep weights, corpora, generated traces and secrets out of Git. Record decision rationale in docs/decisions.md.
