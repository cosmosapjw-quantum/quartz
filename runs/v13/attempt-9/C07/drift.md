# C07 Drift Audit

- 9-lane virtual-clock parity (v1.1.0 vs v1.2.0 vs v1.3): `0` mismatches across `1279` reqs.
- Tier-(1,12,48) CUDA graph max abs err: `{'Combo171': 1.043081283569336e-06, 'Gen2-174': 9.834766387939453e-07}` (<= 1e-4).
- External oracles: Othello6/8 500x2 `{'6': 0, '8': 0}`, Chess 500 `0`, 8 engines illegal `0`, Renju 305 `0`.
- Extra engines detected on PATH: `[]`.
- Verdict: VERIFIED.
