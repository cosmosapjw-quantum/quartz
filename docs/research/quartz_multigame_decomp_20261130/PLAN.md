# Quartz multi-game decomposition implementation plan

**Goal:** Connect pinned public engines and a frozen Gomoku evaluator to Quartz's native generic MCTS in an opt-in research binary, then isolate cap, root proof and finite-vote stopping on matched evaluator and states.
**Architecture:** OpenSpiel is a resident external rules authority. Rust implements the existing GameState/Evaluator interfaces over a serial JSON-lines protocol, uses the real MctsEngine, and measures evaluator boundary calls, rules requests, inner work, visits and wall time separately. Stockfish shallow search, GNU Go estimated score, OpenSpiel Hex deterministic rollouts, and the existing frozen Gomoku neural evaluator have different cost semantics; no cross-game calls-as-FLOP comparison.
**Tech stack:** Rust existing crate, Python 3.12, OpenSpiel 2.0.2, Stockfish 16, GNU Go 3.8, existing frozen Quartz small NN.

## Global constraints
No production default or old experiments changed; no model training. Freeze game rules and assets; no tuning on challenge results. Explicitly separate proof-only terminal gates, generic vote lock, budget shrinkage, prior-only, and original domain-specific incumbent. Any capped continuation is right-censored, not a draw. Record all exceptions. This is a scoped transfer pilot, not P2 certification or a claim about full-strength chess/Go/Hex.

1. Intake: apt download/extract Stockfish/GNU Go; wheel-only isolated OpenSpiel installation; record versions, sha256, licenses and UCI/GTP smoke. No system installation.
2. Bridge: add standalone opt-in Rust binary using existing MctsEngine and vote_certificate_quiescent. Reject invalid histories/values, audit terminal convention, gate with exact terminal child/sole legal; Gomoku additionally use unmodified K47 combined interval proof. Keep baseline and proof/lock arms identical except named switch.
3. Run: freeze deterministic state panel before running; compare prior, fixed16/fixed32/fixed64, proof-only, lock-only, both at32, and both at16. Verify equal-cap vote lock matches unlocked recommendation on every paired root; independently validate selected action and terminal payoff via OpenSpiel. Game-level small matched paired continuation only; censor unresolved horizons.
4. Analyze: per-game route counts, call and visit ratios, wall/cpu, actual internal work counters, same-cap decision fidelity, root reference agreement, proof correctness, and bounded whole-game outcomes. Do not label reference disagreement as regret without oracle. Preserve raw rows, failures, manifest, next steps, commit and backup.
