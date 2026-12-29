# R04 Drift Audit (attempt-3)

- Verified Manski censoring bounds `[345, 3535] us`, mandatory overrun `8550 us > 8000 us`, and two-block union `39/400`.
- New proposition `H-R04-PEER-ISOLATION`: per-lane non-blocking sockets isolate hung peers with 0 cross-lane lock wait and `<100ms` teardown.
- Verdict: VERIFIED.
