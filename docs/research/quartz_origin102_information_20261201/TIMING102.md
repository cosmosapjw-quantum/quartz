# Origin102 serial matched-root cost

The measured workload contains 504 requests from 24 historical opening families. Each arm replayed each root three times. The 168 first context/arm requests and process setup costs are reported separately.

| Arm | Calls | Visits | Own CPU (ms) | Wall (ms) | Bridge bytes |
|---|---:|---:|---:|---:|---:|
| B32 | 33.000 | 32.000 | 156.0247 | 154.4386 | 152138.2 |
| PAID_PRIOR | 1.042 | 0.042 | 6.2773 | 6.1581 | 9244.1 |
| CAL_PRIOR | 1.000 | 0.000 | 6.2552 | 6.2518 | 8275.8 |
| FIXED_ADD | 3.000 | 2.000 | 17.5152 | 17.2728 | 21082.7 |
| FIXED_FULL | 3.000 | 2.000 | 17.7765 | 17.6041 | 21082.7 |
| KG_ADD | 1.000 | 0.000 | 6.9444 | 6.8911 | 8275.9 |
| KG_FULL | 1.000 | 0.000 | 7.3030 | 7.1960 | 8276.0 |

Each value is the equal-family mean per measured query through the frozen audited arena entry point.

| Matched contrast | CPU difference (ms) | 95% family bootstrap interval (ms) |
|---|---:|---:|
| PAID_PRIOR-B32 | -149.7474 | [-184.1914, -118.9087] |
| CAL_PRIOR-B32 | -149.7695 | [-184.5143, -118.9101] |
| FIXED_ADD-B32 | -138.5095 | [-171.5645, -109.4268] |
| FIXED_FULL-B32 | -138.2482 | [-170.6064, -109.4721] |
| KG_ADD-B32 | -149.0803 | [-183.6788, -118.2461] |
| KG_FULL-B32 | -148.7217 | [-183.3239, -118.0279] |
| CAL_PRIOR-PAID_PRIOR | -0.0222 | [-1.2690, 0.9914] |
| FIXED_ADD-PAID_PRIOR | 11.2379 | [9.2493, 13.6844] |
| FIXED_FULL-PAID_PRIOR | 11.4992 | [9.3726, 13.8462] |
| KG_ADD-PAID_PRIOR | 0.6671 | [-0.5433, 1.8156] |
| KG_FULL-PAID_PRIOR | 1.0257 | [-0.2882, 2.0862] |
| FIXED_ADD-CAL_PRIOR | 11.2601 | [9.2595, 13.4724] |
| FIXED_FULL-CAL_PRIOR | 11.5214 | [9.2338, 14.1561] |
| KG_ADD-CAL_PRIOR | 0.6893 | [0.1223, 1.2399] |
| KG_FULL-CAL_PRIOR | 1.0479 | [0.2233, 2.0585] |
| FIXED_FULL-FIXED_ADD | 0.2613 | [-1.3410, 1.8742] |
| KG_FULL-KG_ADD | 0.3586 | [-0.5819, 1.3355] |
| KG_ADD-FIXED_ADD | -10.5708 | [-12.6568, -8.5224] |
| KG_FULL-FIXED_FULL | -10.4735 | [-13.1115, -8.2759] |

The Bayesian bootstrap uses 8,192 shared Dirichlet draws over the observed families. TIMING102.json contains all cost contrasts and intervals, the family means, startup measurements and raw receipt identity. This replay contributes zero game-strength observations.
