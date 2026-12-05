# Origin157 observed results

All figures below describe the finite frozen campaign. Completion intervals are not confidence intervals.

- Verified fits/inference: 414/414; original SGD updates: 19872.
- Native games: 1104 including 0 conditional PC/P games; external starts:76.
- Binding:736 calibration cells, frozen known-horizon scope rule,736 independent-window validation cells.

| Namespace | Event | Six-family gain | Completion lower | Completion upper | Eligible |
|---|---|---:|---:|---:|---|
| cost | pc_vs_p_fit | -0.077538316 | -0.077538316 | -0.077538316 | True |
| cost | q_vs_pc_fit | -0.14977873 | -0.14977873 | -0.14977873 | True |
| cost | binding_selected_fixed_logical | -0.056338432 | -0.056338432 | -0.056338432 | True |
| cost | binding_gate_fixed_logical | -0.87620586 | -0.87620586 | -0.87620586 | True |
| cost | binding_model_fixed_logical | -0.099957253 | -0.099957253 | -0.099957253 | True |
| cost | binding_model_gate_fixed_logical | 0.024710203 | 0.024710203 | 0.024710203 | True |
| cost | binding_selected_cpu | 0.034912798 | 0.034912798 | 0.034912798 | True |
| cost | binding_gate_cpu | -0.043722888 | -0.043722888 | -0.043722888 | True |
| cost | binding_model_cpu | -0.013907986 | -0.013907986 | -0.013907986 | True |
| cost | binding_model_gate_cpu | 0.028923507 | 0.028923507 | 0.028923507 | True |
| cost | shadow_costvar_vs_uniform | -7.2643442 | -7.2643442 | -7.2643442 | True |
| learning | m_vs_f_test | 0.0019629402 | 0.0019629402 | 0.0019629402 | True |
| learning | pc_vs_p_test | 0 | 0 | 0 | False |
| learning | q_vs_pc_test | 0.00020885986 | 0.00020885986 | 0.00020885986 | True |
| learning | shadow_m_vs_f | -0.0011517824 | -0.0011517824 | -0.0011517824 | True |
| learning | shadow_costvar_vs_uniform | -0.0031526113 | -0.0031526113 | -0.0031526113 | True |
| learning | coreset_vs_full | -0.0013370481 | -0.0013370481 | -0.0013370481 | True |
| learning | teacher_route_vs_f | 0.0029561894 | 0.0029561894 | 0.0029561894 | True |
| strength | m_vs_f_native | -0.035763889 | -0.16631944 | 0.094791667 | True |
| strength | q_vs_p_native | 0.014583333 | -0.10555556 | 0.13472222 | True |
| strength | external_m_vs_f_diagnostic | missing | missing | missing | False |

## Exactness and cost boundaries

{
  "PC/P": {
    "accepted_steps_equal": 69,
    "gradient_arrays_exact": 69,
    "guard_decision_projection_bytes_equal": 69,
    "model_bytes_equal": 69
  },
  "Q/PC": {
    "accepted_steps_equal": 40,
    "gradient_arrays_exact": 0,
    "guard_decision_projection_bytes_equal": 0,
    "model_bytes_equal": 2
  }
}

PC/P guard equality refers to the explicitly documented canonical decision projection; full ledger bytes also include different timing/provider metadata. Q/PC numerical differences are retained per tensor.

Inner actual_fit CPU and complete lane invocation CPU are nested and are reported separately. External oracle/compute classes remain diagnostic; no missing outcome is converted to a draw.

Analysis source SHA256: `d77bf48b015a982e61f2e7aeef53c796671cd47d7f0270429968c58b84b7b49c`.
Input manifest SHA256: `eedb45055ca74abe26064feaf2bd149e43845732a54e65bc44afaa9f935984b2`.
