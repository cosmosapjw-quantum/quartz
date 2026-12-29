# L01 Drift Audit (attempt-4)

- Re-aggregated all 72 paired + 9 multi-gen v1.2 fits directly from raw JSONL.
- Anomalies confirmed: Go MSE degraded all heads=True, Connect4 MSE degraded all heads=True, Quartz CE worse vs Fixed all heads=True.
- Cross-referenced 16 historical CUDA exploratory fits (`recovery-20261229/gpu_summary.json`; separated from fresh L02 regenerated self-play).
- All 5 leak & CE-normalization fixtures detected.
- Verdict: VERIFIED.
