# C07 prospective results

Status: implementation-verified trajectories and receipts; exploratory scientific evidence. All planned770 matches executed:759terminal and11chess horizon-censored. Total9734played plies and326446physical evaluator calls in games. Root diagnostics/build/timing calls are separate. NN12families ×3checkpoints remain12statistical clusters; Rapfi12. Multigame has4families in chess/Go5/Hex5 and2 in Go9/Hex7. Hex evaluators share family designs and are never pooled.

Utility U=Y−lambda C uses signed payoff Y and own physical calls. Display score=(Y+1)/2. lambdaNN=.01,Rapfi=.002,allmulti=.01. Censor utility bounds use realized cost up to the frozen horizon; future cost is unobserved. They are not full-completion cost bounds. One baseline selfmirror provides both seats with exactly zero averaged payoff.

## NN

|Arm|W–D–L|Score|Own calls/game|Calls/move|CPU ms/game|Net U|
|---|---:|---:|---:|---:|---:|---:|
|B32|36–0–36|0.500000|80.208333|19.379195|278.9703|-0.802083|
|COMPACT_GEOM|58–0–14|0.805556|1.222222|0.382609|5.6922|0.598889|
|PAID_PRIOR|59–0–13|0.819444|1.194444|0.382222|8.2772|0.626944|
|PC_ADD|59–0–13|0.819444|1.152778|0.365639|8.5585|0.627361|
|PC_JOINT|59–0–13|0.819444|1.166667|0.363636|10.1212|0.627222|
|SAFE_PRIOR0|49–0–23|0.680556|1.625000|0.341108|8.2392|0.344861|

Baseline W/D/L counts are logical seats of one physical selfmirror per family/checkpoint, not twice as many independent games.

## RAPFI

|Arm|W–D–L|Score|Own calls/game|Calls/move|CPU ms/game|Net U|
|---|---:|---:|---:|---:|---:|---:|
|B128|12–0–12|0.500000|943.041667|92.758197|276.2707|-1.886083|
|BROAD4|12–0–12|0.500000|437.208333|40.828794|165.8086|-0.874417|
|D100|11–0–13|0.458333|375.333333|39.336245|138.2491|-0.834000|
|D50|10–0–14|0.416667|460.750000|40.955556|182.1974|-1.088167|
|GUARD99|11–0–13|0.458333|375.333333|39.336245|143.2788|-0.834000|
|Q64|11–0–13|0.458333|412.958333|38.119231|178.8481|-0.909250|

Baseline W/D/L counts are logical seats of one physical selfmirror per family/checkpoint, not twice as many independent games.

## Seven multigame lanes

|Lane|Arm|Terminal W/D/L; censored|Own calls/game|Mean ΔU bound vs B32 mirror|
|---|---|---|---:|---|
|chess|BROAD4|0/6/0;2|663.875|[0.257500,0.757500]|
|chess|D100|0/6/0;2|553.625|[1.360000,1.860000]|
|chess|D50|0/6/0;2|556.250|[1.333750,1.833750]|
|chess|GUARD99|0/6/0;2|553.625|[1.360000,1.860000]|
|chess|PL32|0/6/0;2|598.000|[0.916250,1.416250]|
|go5|BROAD4|4/0/4;0|187.000|[0.146250,0.146250]|
|go5|D100|3/1/4;0|185.500|[0.036250,0.036250]|
|go5|D50|3/1/4;0|176.250|[0.128750,0.128750]|
|go5|GUARD99|3/1/4;0|185.500|[0.036250,0.036250]|
|go5|PL32|4/0/4;0|152.500|[0.491250,0.491250]|
|go9|BROAD4|1/0/3;0|812.750|[-1.992500,-1.992500]|
|go9|D100|2/0/2;0|597.000|[0.665000,0.665000]|
|go9|D50|2/0/2;0|603.000|[0.605000,0.605000]|
|go9|GUARD99|2/0/2;0|597.000|[0.665000,0.665000]|
|go9|PL32|2/0/2;0|647.250|[0.162500,0.162500]|
|hex7_mohex|BROAD4|2/0/2;0|67.500|[0.220000,0.220000]|
|hex7_mohex|D100|2/0/2;0|74.000|[0.155000,0.155000]|
|hex7_mohex|D50|2/0/2;0|75.000|[0.145000,0.145000]|
|hex7_mohex|GUARD99|2/0/2;0|74.000|[0.155000,0.155000]|
|hex7_mohex|PL32|2/0/2;0|67.500|[0.220000,0.220000]|
|hex7_rollout|BROAD4|3/0/1;0|81.250|[0.897500,0.897500]|
|hex7_rollout|D100|2/0/2;0|70.000|[0.510000,0.510000]|
|hex7_rollout|D50|2/0/2;0|72.000|[0.490000,0.490000]|
|hex7_rollout|GUARD99|2/0/2;0|70.000|[0.510000,0.510000]|
|hex7_rollout|PL32|2/0/2;0|77.750|[0.432500,0.432500]|
|hex_mohex|BROAD4|5/0/3;0|93.875|[0.397500,0.397500]|
|hex_mohex|D100|4/0/4;0|90.500|[0.181250,0.181250]|
|hex_mohex|D50|4/0/4;0|91.750|[0.168750,0.168750]|
|hex_mohex|GUARD99|4/0/4;0|90.500|[0.181250,0.181250]|
|hex_mohex|PL32|4/0/4;0|99.250|[0.093750,0.093750]|
|hex_rollout|BROAD4|5/0/3;0|76.875|[0.402500,0.402500]|
|hex_rollout|D100|4/0/4;0|74.750|[0.173750,0.173750]|
|hex_rollout|D50|4/0/4;0|66.750|[0.253750,0.253750]|
|hex_rollout|GUARD99|4/0/4;0|74.750|[0.173750,0.173750]|
|hex_rollout|PL32|4/0/4;0|79.375|[0.127500,0.127500]|

## Interpretation and decisions

NN: the trio each changed one loss to one win relative to GEOM:59/72 versus58/72. All score gain comes from the same opening job0 and checkpoint211. PC_ADD and PC_JOINT add no observed score benefit over PAID_PRIOR. Their reported empirical-support Bayesian-bootstrap lower score bounds must not be treated as unseen-family evidence; zero observed negative support produces that feature. Controller CPU increased despite zero same-history extra evaluator calls. Keep the current compact GEOM as runtime control; the paid-prior heads are opt-in research candidates, not a default strength upgrade.

Rapfi: D100 and GUARD99 are exact same-path/call implementations in24 games and459roots. The new constant delta0.5 worsened mean cost-adjusted outcome versus the guard by0.254167; its family Bayesian-bootstrap95% interval is[-0.640224,-0.068369]. It is retained as a negative result and future state-conditional mutation ingredient, not promoted. D100 versus Q64 mean net gain0.07525 has interval[-0.074618,0.225043].

Multigame:44 D100/GUARD99 role pairs have identical histories, roots, calls and inner work. Go9 all22games terminated after857plies/28184calls with empty engine stderr, passing beyond the previously reproduced accumulation failure. D50 and BROAD4 have game-dependent tradeoffs; Go9 BROAD4 net−1.9925 while some Hex means are positive. All2/4family pilots remain too small for strength/NI certification. Chess11censors retain payoff bounds, and baseline zero-sum cancellation tightens them without guessing outcomes.

Bayesian inference: the main analysis uses5000 Dirichlet(1) family-weight draws; the multigame audit, frozen separately before outcomes, uses8192. Both share draws for paired arm contrasts within their analysis. The generic5000 wording in WEIGHT_UPDATE_PLAN100 was broader than the actual frozen multigame code; see ANALYSIS_PROTOCOL100.md. These are empirical-support posterior summaries, not calibrated frequentist guarantees, multiplicity-adjusted discoveries, or a full prior over unseen families. All prespecified arms are retained.

MathHarness: new evidence locks assimilated exactly once. PAID_ALL and PREDCODING added to the16384-slot bank; matched PAID_PRIOR−GEOM,PC_ADD−PAID_PRIOR,PC_JOINT−PC_ADD associate with PAID_ALL,PREDCODING,INTERACTION respectively. Other invariant genes receive zero fresh contrast credit. Proposal policies remain separated by evaluator/game/size; D100/GUARD99 are one semantic policy. Adding genes changes old normalized multiplicities even without negative evidence, so compare raw masses as well.

New bank: {"ALL": 1087, "CORE": 1017, "DIAG_LCB": 809, "ENTROPIC": 1696, "FISH": 2044, "HURDLE": 1386, "INTERACTION": 2160, "MEAN": 1617, "NET_LCB": 1005, "PAID_ALL": 1204, "PREDCODING": 1020, "SHORT": 1339}

No fixed model was refit from these arena outcomes. No original P2/A1 noninferiority claim or biological FEP/IIT claim is established. C08 measured timing and C09 independent review remain separate evidence gates.

Inputs: {"MAIN_ANALYSIS100.json": "0a163408a6d55ae04383df46f7b6b6d8754fbc209776ce8c2a84a5dda21c0a83", "MULTIAUDIT100.json": "b7de7acfcb6f90de7133596acba1ef150275ca1c65cba595dbc2105491093100", "WEIGHT_UPDATE100.json": "785db7018e183c6bead40206bfb9e8bf2bf1244ebac29ecc4537ec88d0b8a078"}
