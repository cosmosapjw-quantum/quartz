# C07 Drift Audit

- 9-lane virtual-clock parity (v1.1.0 vs v1.2.0 vs v1.3): `0` mismatches across `1279` reqs.
- Tier-(1,12,48) CUDA graph max abs err: `{'Combo171': 9.5367431640625e-07, 'Gen2-174': 2.9206275939941406e-06}` (<= 1e-4).
- External oracles: Othello6/8 500x2 `{'6': 0, '8': 0}`, Chess 500 `0`, 8 engines illegal `0`, Renju 305 `0`.
- Extra engines detected on PATH: `[]`.
- Verdict: PASS.
