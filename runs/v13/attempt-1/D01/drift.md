# D01 Drift Audit

- Replayed v1.2 extreme input (`gomoku15_omok`, `i=6`, `Gen2-174`) across recorded-reply, 15ms injected delay, live CUDA low/CPU/GPU/CPU+GPU, 2-peer burst, and slow peer.
- Synthetic 15ms injection accurately attributed to `prefetch0` (`injection_attributed_to_pf0=True`).
- Unrecoverable original OS preemption at load=32.65 disclosed explicitly.
- Verdict: PASS.
