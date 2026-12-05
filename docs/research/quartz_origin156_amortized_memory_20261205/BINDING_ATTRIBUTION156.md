# Origin156 binding cost attribution

Observed complete-cost decomposition for N156-C07; no new experiment or allocation credit.

1472 distinct raw cells form 368 four-scope tables: 184 fixed-logical and 184 CPU-limited. Windows 0 and 1 repeat 184 semantic contexts.

Scopes are C00=legacy155, C10=model, C01=gate, C11=model_gate. All costs include the native process lifetime and client CPU once.

\[2\phi_M=(C_{00}-C_{10})+(C_{01}-C_{11}),\quad 2\phi_G=(C_{00}-C_{01})+(C_{10}-C_{11}).\]

Every table satisfies the integer identity `2phi_M + 2phi_G = 2(C00-C11)`. Negative components are preserved.

Fixed-logical tables with a parity violation: **0**. Parity compares policy, chosen move, value, model identity and logical work against legacy155 for all three other scopes.

## Equal-family normalized means

Each cell is normalized by its own C00 before aggregation. Values below are dimensionless; multiply by 100 for percent of baseline CPU.

| Resource | Queries | Tables | Model/C00 | Gate/C00 | Saving/C00 | Interaction/C00 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed_logical | 1 | 46 | 0.0397153561 | -0.0404182965 | -0.000702940379 | -0.195312981 |
| fixed_logical | 2 | 46 | -0.0150516423 | -0.00120257152 | -0.0162542138 | 0.000111836679 |
| fixed_logical | 8 | 46 | 0.00959289896 | 0.0522739488 | 0.0618668478 | -0.143184449 |
| fixed_logical | 32 | 46 | 0.116468539 | 0.0189073281 | 0.135375867 | -0.0350194918 |
| cpu | 1 | 46 | -0.029403672 | 0.00258638996 | -0.0268172821 | -0.0967032713 |
| cpu | 2 | 46 | -1.02337266e-05 | -0.0104407324 | -0.0104509662 | 0.00491467071 |
| cpu | 8 | 46 | 0.0516721618 | 0.0177950876 | 0.0694672494 | -0.0202540024 |
| cpu | 32 | 46 | 0.114857324 | -0.00137042191 | 0.113486902 | -0.0151942158 |

## Family means by length

| Resource | Queries | Family | Model/C00 | Gate/C00 | Saving/C00 | Interaction/C00 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| fixed_logical | 1 | tictactoe | -0.0703471634 | -0.000883052425 | -0.0712302158 | -0.111579307 |
| fixed_logical | 1 | chess | 0.290278491 | -0.124398973 | 0.165879518 | -1.1106941 |
| fixed_logical | 1 | go | -0.035730929 | 0.00243665328 | -0.0332942757 | -0.0326873854 |
| fixed_logical | 1 | gomoku | -0.0301383798 | -0.046228865 | -0.0763672447 | -0.0221783971 |
| fixed_logical | 1 | connect4 | 0.0190885339 | -0.0401310865 | -0.0210425526 | 0.0642137229 |
| fixed_logical | 1 | hex | 0.0651415844 | -0.0333044554 | 0.031837129 | 0.0410475844 |
| fixed_logical | 2 | tictactoe | -0.0290534871 | -0.0140589725 | -0.0431124595 | 0.0311750386 |
| fixed_logical | 2 | chess | 0.0299054853 | 0.0361387137 | 0.066044199 | 0.0703369814 |
| fixed_logical | 2 | go | -0.0323758704 | -0.0174786673 | -0.0498545377 | -0.021590148 |
| fixed_logical | 2 | gomoku | -0.0210657473 | 0.0161606411 | -0.00490510619 | -0.048620401 |
| fixed_logical | 2 | connect4 | -0.0418553706 | 0.0224827298 | -0.0193726408 | 0.0926046153 |
| fixed_logical | 2 | hex | 0.0041351362 | -0.050459874 | -0.0463247378 | -0.123235066 |
| fixed_logical | 8 | tictactoe | -0.0723311271 | 0.120101469 | 0.047770342 | -0.183172815 |
| fixed_logical | 8 | chess | 0.244918882 | 0.0671989542 | 0.312117837 | 0.0342878542 |
| fixed_logical | 8 | go | -0.00162728766 | -0.0295375303 | -0.031164818 | -0.0730397573 |
| fixed_logical | 8 | gomoku | -0.00453566249 | -0.0179693947 | -0.0225050571 | 0.016124902 |
| fixed_logical | 8 | connect4 | -0.0170456587 | -0.00780137692 | -0.0248470356 | -0.149559618 |
| fixed_logical | 8 | hex | -0.0918217527 | 0.181651572 | 0.0898298188 | -0.503747259 |
| fixed_logical | 32 | tictactoe | 0.12255603 | 0.0947786847 | 0.217334715 | 0.112850428 |
| fixed_logical | 32 | chess | 0.434350025 | 0.00615728618 | 0.440507311 | -0.0412692363 |
| fixed_logical | 32 | go | 0.0324531872 | 0.00127669781 | 0.033729885 | -0.00813154313 |
| fixed_logical | 32 | gomoku | 0.0168974232 | -0.00842076056 | 0.00847666268 | -0.00639453648 |
| fixed_logical | 32 | connect4 | 0.133412431 | -0.0259381446 | 0.107474286 | -0.13002675 |
| fixed_logical | 32 | hex | -0.0408578648 | 0.0455902049 | 0.00473234006 | -0.137145313 |
| cpu | 1 | tictactoe | 0.0888117277 | 0.0313385095 | 0.120150237 | 0.12970657 |
| cpu | 1 | chess | -0.0180312558 | -0.00713825914 | -0.0251695149 | -0.524903968 |
| cpu | 1 | go | -0.00214689326 | -0.00910646814 | -0.0112533614 | -0.0517610191 |
| cpu | 1 | gomoku | -0.0266261559 | -0.0259105451 | -0.052536701 | -0.0237851843 |
| cpu | 1 | connect4 | -0.153448158 | -0.02978075 | -0.183228908 | -0.00809950502 |
| cpu | 1 | hex | -0.0649812974 | 0.0561158526 | -0.00886544482 | -0.101376521 |
| cpu | 2 | tictactoe | -0.0277161896 | -0.00639328107 | -0.0341094707 | 0.0353907133 |
| cpu | 2 | chess | 0.086078585 | -0.0299398258 | 0.0561387592 | 0.0428713392 |
| cpu | 2 | go | -0.010666089 | -0.0189695132 | -0.0296356022 | 0.0318486297 |
| cpu | 2 | gomoku | -0.0285696618 | -0.00605609694 | -0.0346257587 | -0.0292975766 |
| cpu | 2 | connect4 | 0.0101780188 | -0.014162009 | -0.00398399016 | 0.0271014908 |
| cpu | 2 | hex | -0.0293660658 | 0.0128763313 | -0.0164897345 | -0.0784265723 |
| cpu | 8 | tictactoe | 0.0253479364 | 0.0446634332 | 0.0700113696 | 0.035709302 |
| cpu | 8 | chess | 0.159847772 | -0.00300906268 | 0.156838709 | 0.0136603894 |
| cpu | 8 | go | 0.0279660145 | 0.0162294906 | 0.0441955051 | 0.0238907772 |
| cpu | 8 | gomoku | 0.0165322459 | 0.00495207234 | 0.0214843182 | -0.0368168085 |
| cpu | 8 | connect4 | 0.0973231781 | -0.0040851213 | 0.0932380568 | -0.0624448237 |
| cpu | 8 | hex | -0.0169841755 | 0.0480197132 | 0.0310355377 | -0.0955228511 |
| cpu | 32 | tictactoe | 0.118693772 | -0.0741218241 | 0.044571948 | -0.323324193 |
| cpu | 32 | chess | 0.298005736 | 0.0230537608 | 0.321059497 | 0.0872365673 |
| cpu | 32 | go | 0.0205592344 | 0.0136383238 | 0.0341975581 | 0.0268523521 |
| cpu | 32 | gomoku | 0.0168385399 | -0.0320386624 | -0.0152001225 | -0.00216074026 |
| cpu | 32 | connect4 | 0.193989277 | 0.0725904994 | 0.266579777 | 0.158844074 |
| cpu | 32 | hex | 0.0410573826 | -0.011344629 | 0.0297127536 | -0.0386133546 |

## Scope and source identities

Total paid CPU across the 1472 distinct binding cells: `102378208441` ns. This sum counts each measured cell once; it is not the Shapley saving.

- C00 runs legacy155 implementation: version/bookkeeping differences confound pure component interpretation.
- This is a decomposition of observed costs, not a causal mechanism or positive-savings guarantee.
- CPU-limited tables can have different realized work and outputs; their decomposition is not equal-work speedup.
- Repeated windows are repeated measurements of one semantic context, not independent trials.
- Integer efficiency is exact; normalized ratios and displayed arithmetic means use floating point.

The JSON retains every raw path/SHA, four actual integer costs, work totals, exact doubled components, path marginals, parity diagnostics and both measurement windows. No confidence interval or causal effect is inferred.

JSON SHA256: `83826756306f9a48bc4486ffd7569d4f5d4eb8c76513642a3c987dfab28a39d4`

| Source | SHA256 |
| --- | --- |
| consumer | `b0b657ba00dd18b5fad104f95a1a8e97fc954afe055ee3b70624462673f514ac` |
| analyzer | `94487d4d27d1956f494fbea693ede82c16cd679cd91d0227a7ab7e4b3ad0f215` |
| fit_reconciler_dependency | `3587256cd008750df3fdf3dd1b9f11c74d2d9806d5fa2d89fadbc9de1781bf63` |
| research_driver | `ce66f7fb3363d73cd5ce82351fb490a9a64ae94fbfe669c2bbc05ac5fa6cfce0` |
| plan | `393508e97fdad17b7177eff31080fb037f39877963e47f537320d183476d98fc` |
| contract | `fe3586270a4f03d63884a5b0b19aba3fc3b9b79ae88f4e7b445549152fb651f4` |
| results | `e3dddb971e1b8453d10481d0a0e8e46a5b41965e7bbbdc79ea82b7f825b04e86` |
