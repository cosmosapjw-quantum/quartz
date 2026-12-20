# L01 Drift Audit

- Re-aggregated all 72 paired + 9 multi-gen v1.2 fits directly from raw JSONL.
- Anomalies confirmed: Go MSE degraded all heads=True, Connect4 MSE degraded all heads=True, Quartz CE worse vs Fixed all heads=True.
- All 5 leak & CE-normalization fixtures detected.
- Verdict: PASS.
