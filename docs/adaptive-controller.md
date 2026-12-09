# Hardware-aware adaptive decoding

Use `generate --cache-mode adaptive` for a request-local controller over cached target decoding, exact neural speculation and greedy linear retrieval. The request starts on cached target decoding. Optional calibrated evidence and previously finalized rounds inform later choices. The policy considers lookaheads 1, 2, 4 and 8 at committed boundaries. The tree reference remains a standalone comparison.

## Choices and evidence

A bucket is keyed by context length (up to 64, 512, 2048, or longer) and method/lookahead. Each estimate tracks elapsed productive round time, committed tokens, drafting, lookup, verification, synchronization and transition time. A new finalized observation gets weight one. The prior estimate has weight min(observation count, 7), yielding a bounded exponential update after eight observations. A zero-commit observation cannot update the quotient.

The policy divides estimated productive round time plus a transition charge by the lesser of expected committed tokens and remaining budget. Transition charge uses the greater of the configured floor and the measured destination entry cost. Three observations are required by default. A new arm must beat the current predicted time per committed token by more than 10%, after at least two rounds and four committed tokens since a method switch. Tie-breaking follows stable arm order. Explicit exploration may gather missing measurements after cold start. It is disabled by default. Hard memory or availability constraints override hysteresis. Candidate length is fixed for each proposal and clipped to the remaining output/context budget.

A decision includes considered methods with costs and memory projections, current and selected arm, evidence count, reason, available hardware measurements, elapsed controller time, prediction error and the measured round outcome. Retrieval hits and accepted tokens are separate signals. A miss or unavailable lookup emits a normal cached target step and records a reason. An unknown failure during live inference terminates the request via the cache context managers.

## Cache and sampling

One target cache prefills the prompt once and stays owned by the request. After a round the cursor identifies the committed history and resident prefix, plus zero or one pending committed token. Switching leaves this target state intact. Entering neural speculation constructs a separate draft cache from the committed history and charges the catch-up cost. Staying neural reuses its committed prefix. Leaving neural releases its cache. Provisional forwards use existing transactions and publish only the accepted resident prefix with the correction or bonus pending.

Cached inference uses the existing target sampling law and seed. Neural speculation uses independent draft RNG draws and the existing exact rejection and residual verifier. The target RNG persists across cached and neural rounds. Decisions use only earlier finalized rounds and the committed boundary, so the per-round verifier preserves the target law under switching. Identical seeds across different strategies need not yield identical samples because the exact neural verifier consumes different RNG draws. Retrieval is considered only for greedy generation.

Streaming emits only committed IDs and retains one byte-level decoder across all rounds. Closing or cancelling the stream releases request-owned cache state.

```powershell
python -m specforge generate --cache-mode adaptive --model models/tokenizers/SmolLM2-360M --revision f8027fd0eaeea54caa13c31d31b9fdc459c38b49 --prompt "The future of AI is" --max-new-tokens 32 --device cuda --offline
```

Supply the relevant local draft/index and matching `--calibration` snapshot for optional arms, or add `--explore` for live measurements. Use `--lookaheads`, `--adaptive-strategies`, `--reserve-mib`, `--min-observations`, `--min-improvement`, `--min-rounds` and `--cooldown-tokens` to configure selection. `--controller-telemetry` writes bounded request traces to standard error without including prompt text. [Calibration](controller-calibration.md) · [Memory policy](hardware-policy.md)

## Greedy schedule and v2 calibration

The current greedy controller scores accepted predecessors one at a time against the target, using the same prefill, mask and position semantics as cached target-only. Proposal selection and request-local strategy telemetry remain active. The target cache never receives a rejected greedy proposal. The v2 policy version invalidates old greedy calibration values because the verification work changed. The earlier packed-target timing applies to the historical v1 schedule. [V2 validation](phase7-v2-validation.md)
