# Origin90 theory-to-code contract

## Data and measurements
PLAN90: immutable evaluator hashes101/41/211, fixed B32 opponent, fresh canonical opening families16 TRAIN/8 CAL/16 TEST/64 ARENA, balanced central/whole and both seats; six workers and one BLAS thread. Exclude every historically planned opening family. Complete GEOM games generate all eligible own-turn stop roots; no root subsampling in the dual identity.

Each root: family,seed,history,stages0/1/2/4,choices mapping GEOM/NEXT/FULL/FULL_G/native mutation to {k,a,nn}, and cont[str(action)][GEOM|FULL_G|C0] with signed actor payoff,own_nn,all_nn,terminal history and move receipts. Native children receive actual search not imputed choices. All terminal games finish; no censored winners.

Episode: complete GEOM and frozen FULL_G game traces; telescope target100*(Y_FULLG-Y_GEOM)-(ownNN_FULLG-ownNN_GEOM); sum actual FULL_G-continuation contrasts over every GEOM own turn. Same-action extraNN retained. Proof/common full-stage cases have exact matching action/cost. Count collection overhead separately from deployment cost.

## Interfaces
paths90.py owns D,ROOT,T,P89 and historical import roots. bridge90.py extends PrefixResident with compact_geom(history,seed,callback), exact cache/callback/choice validation and incoming wire-byte counter. common90.py exposes frozen_inputs(),search(resident,history,name,seed,ctx,model=None),play(...),continuation(...). collect90.py writes immutable per-split shards and hashes.

policy90.py fits TRAIN-only categorical joint support in signed payoff and total ownNN, controls mean/Cantelli/KL or Gaussian bridge, with INFO/GEO/ADD/JOINT contexts. callback permits at most one rescue override at a frozen GEOM stop; FULL continues to4 and NEXT resumes frozen GEOM downstream. Joint/additive context is the bounded predictive-dependence ablation. EVSI is a TRAIN acquisition ordering primitive and is compared under fixed measured collection-call cap with variable retained family mass; never called a live MCTS guarantee.

fit90.py chooses on CAL family-mean utility subject to no observed signed-payoff loss against GEOM; C0 continuation remains diagnostic; model and exact code/plan/TRAIN/CAL locks are published before TEST/ARENA. Historical off-policy labels update proposal priorities but do not become exchangeable on-policy posterior observations. Mean/robust variants and no-info ablation remain explicit experimental comparators.

## Acceptance and errors
Compact mode is opt-in and requires native GEOM request. Default full mode remains. Native GEOM coefficients/arithmetic and fallback payload remain unchanged. Preserve chosen move,cap,kind,cache keys/hits/physical/logical counters,geom decisions; fallback full snapshots are retained. Compare full-game histories,score,ownNN and canonical scientific receipts. CPU/wall/bytes may change.

Compare actual signed gain integer equality, legal safe choices, evaluator callback row count, canonical train/test overlap zero, one-family weight normalization, model/data hashes. Whole-root memory profiling on small same-NN samples is separate from kernel allocation. Report cost and score by paired opening-family bootstrap; do not duplicate aliases as independent evidence.
