# Origin73: entropic coupling and continuous innovation

## Decision

NO_PROMOTION. Adopt support-constrained marginal preservation and C0 semantic baseline as verified research infrastructure; retain O71 as frozen decision baseline. Do not promote any acquisition policy. Gaussian conditional observation model and order-9 quadrature remain limited. No post-test tuning.

## Provenance and scope

Parent 3b8bdb1be3a08f98dbd18135db5051b42eedb14f725cbe0c4b3bb9ab741f96dd (plan hash); frozen model SHA256 316d668adead02023cbc592cb122fb2432a5c92ba0e6a9a7838125a247501894; 60 fresh D4 families disjoint from 3764 families in 36 previous locks; 16 fixed pretrained checkpoints. All NN games same-evaluator B32, Rapfi fixed caps independently vs same B128. No new network training, no native subagent, no GPU. Native resident72 binary and sources verified byte-identical to parent; prior Rust suite not rerun. No independent NN inference.

New DEV: {'diagnostic_logical': 10120, 'diagnostic_physical': 10103, 'extra_physical': 2873, 'games': 4338, 'logical': 312976, 'moves': 39384, 'physical': 312976, 'requests': 1446, 'roots': 723}; fit splits {'CAL': {'families': 14, 'roots': 203, 'source': {'NEW': 203}}, 'LOCALTEST': {'families': 11, 'roots': 112, 'source': {'NEW': 112}}, 'TRAIN': {'families': 55, 'roots': 891, 'source': {'HIST': 483, 'NEW': 408}}}; exclusions []; historical TRAIN only. Independently reproduced counts: {'both_nonzero': 43, 'both_zero': 587, 'census_roots': 723, 'diagnostic_physical': 10103, 'extra_physical': 2873, 'opposed': 1, 'regime_reversal': 2, 'requests': 1446}.

## Derived and checked

Finite CDF compatibility iff the two marginals admit a coupling supported on |i-j|<=4 (common quantile construction). Strictly positive empirical reference on feasible cells; KL projection with IPF, tolerance 1e-12, fallback on infeasibility or cap. Preserves O71 marginal means and no-buy action. R07 exact checks: 100 CDF/quantile and 21 affine KL; 3 Python tests. Continuous innovation, common/differential projections, same-model affine posterior invariance, weighted ridge and shared covariance (TRAIN only). Gaussian not asserted physical truth. EVSI via mixture Gauss-Hermite; n=9 frozen policy; n=15/21 diagnostic only. Gibbs and Fisher retained as diagnostics, not intrinsic reward.

## Fit and held-out root diagnostics

### CAL

IPF: {'examples': [{'actual': [0.0, 0.0, 0.0], 'base': 2, 'choice': 2, 'id': 11, 'net': 0.0009847263737081417, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 2, 'choice': 2, 'id': 37, 'net': 0.00038144908869849805, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 1, 'choice': 1, 'id': 62, 'net': 0.0027738680367135112, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 2, 'choice': 0, 'id': 63, 'net': 0.0022213584869663914, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 0, 'choice': 0, 'id': 122, 'net': 0.002122918474060341, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 2, 'choice': 2, 'id': 149, 'net': 0.00015689683626957888, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 1, 'choice': 2, 'id': 151, 'net': 0.0021718870571435043, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 1, 'choice': 0, 'id': 156, 'net': 0.001844799590539607, 'op': 7, 'source': 'NEW'}], 'ipf': {'OK': 203, 'iterations': 7094, 'max_iter': 49, 'min_slack': 0.7860529305780284}, 'max_marginal_error': 9.990896998601784e-13, 'quadrature_errors': {'RAW:full:15-21': 6.356220563329433e-05, 'RAW:full:9-21': 0.00015908049007139582, 'RES:common:15-21': 9.810968379675997e-05, 'RES:common:9-21': 0.00020557932247181315, 'RES:diff:15-21': 0.0001774390397271423, 'RES:diff:9-21': 0.00044662361908175737, 'RES:full:15-21': 0.00011932060969703246, 'RES:full:9-21': 0.0002541384229813267, 'RES:single:15-21': 9.972835228951396e-05, 'RES:single:9-21': 0.0001836094239412024}}

| mode | metrics |
|---|---|
| PRIOR | {'counts': {'roots': 203}, 'point': {'brier': 0.36339053262886123, 'kl_reference': 0.039701751892058205, 'nll': 1.0860835834278955, 'oracle_regret': 0.03541136556403732}} |
| RAW:full | {'counts': {'above_price': 6, 'changed': 104, 'harm': 6, 'help': 2, 'other_target': 15, 'pairs': 406}, 'point': {'always_net': -0.017060785976816515, 'conditional_nll': -5.347274851092435, 'evsi': 0.0013409035129136025, 'fish': 0.0003309876251711448, 'max_martingale': 3.834579875849897e-11, 'mi': 0.0213663108221727, 'null_nll': -5.333373886565828, 'observation_nll': -5.334207774631133, 'posterior_brier': 0.35934544421532655, 'posterior_nll': 1.0730165069665876, 'smooth': 0.0003179986269464176}} |
| RES:common | {'counts': {'above_price': 2, 'changed': 91, 'harm': 4, 'help': 0, 'other_target': 9, 'pairs': 406}, 'point': {'always_net': -0.015788521345773257, 'conditional_nll': -1.1449280928393724, 'evsi': 0.0008545439928160369, 'fish': 0.00029810751043963694, 'max_compression_violation': 7.946454431257376e-08, 'max_martingale': 8.442044979739549e-11, 'mi': 0.018790723666399712, 'null_nll': -1.1230938072427425, 'observation_nll': -1.120499045193872, 'posterior_brier': 0.3556697255403492, 'posterior_nll': 1.061654535782396, 'smooth': 0.0002822241366501941}} |
| RES:diff | {'counts': {'above_price': 30, 'changed': 101, 'harm': 7, 'help': 4, 'other_target': 11, 'pairs': 406}, 'point': {'always_net': -0.015152389030251628, 'conditional_nll': -3.951363929775443, 'evsi': 0.0015571690464479219, 'fish': 0.00026196459738372403, 'max_compression_violation': 0, 'max_martingale': 1.449374925632796e-10, 'mi': 0.01257009137419935, 'null_nll': -3.9432288998364506, 'observation_nll': -3.942155737761215, 'posterior_brier': 0.3598972201907705, 'posterior_nll': 1.0768753914136675, 'smooth': 0.0002534827232282703}} |
| RES:full | {'counts': {'above_price': 77, 'changed': 132, 'harm': 9, 'help': 4, 'other_target': 13, 'pairs': 406}, 'point': {'always_net': -0.024411648289510885, 'conditional_nll': -5.670124991098713, 'evsi': 0.0024285139797955704, 'fish': 0.0005152127567905849, 'max_martingale': 7.944067625942353e-11, 'mi': 0.022172155335039426, 'null_nll': -5.649528614058904, 'observation_nll': -5.652899297367107, 'posterior_brier': 0.3572290607606828, 'posterior_nll': 1.0688578896962964, 'smooth': 0.0004916351878540754}} |
| RES:single | {'counts': {'above_price': 19, 'changed': 58, 'harm': 2, 'help': 0, 'other_target': 8, 'pairs': 406}, 'point': {'always_net': -0.007901894260672889, 'conditional_nll': -1.7125051642048725, 'evsi': 0.0005767722171560466, 'fish': 0.000160890350360555, 'max_compression_violation': 0, 'max_martingale': 8.519057681510844e-11, 'mi': 0.01033749989372328, 'null_nll': -1.6965725653742, 'observation_nll': -1.700199574445882, 'posterior_brier': 0.35958471636378564, 'posterior_nll': 1.0737779936689038, 'smooth': 0.0001533841848176834}} |

| policy | local actual forced outcomes / costs |
|---|---|
| C0 | {'counts': {'buy': 0, 'changed': 0, 'harm': 0, 'help': 0, 'one': 0, 'physical': 0, 'quad9_21_policy_disagree': 0, 'roots': 203, 'two': 0}, 'point': {'gain': 0.05810008481764207, 'gain_FREE': 0.060644614079728584, 'gain_MA4': 0.05555555555555555, 'incremental': 0.0, 'root_net': 0.05810008481764207, 'whole_net_FREE': 0.06433135425501839, 'whole_net_MA4': 0.05931156347186882}} |
| COMMON | {'counts': {'buy': 2, 'changed': 2, 'harm': 1, 'help': 0, 'one': 0, 'physical': 4, 'quad9_21_policy_disagree': 0, 'roots': 203, 'two': 2}, 'point': {'gain': 0.04884082555838281, 'gain_FREE': 0.051385354820469326, 'gain_MA4': 0.046296296296296294, 'incremental': -0.009306474413344642, 'root_net': 0.04879361040429742, 'whole_net_FREE': 0.054839694656488566, 'whole_net_MA4': 0.049819903873338976}} |
| DIFF | {'counts': {'buy': 30, 'changed': 11, 'harm': 0, 'help': 3, 'one': 0, 'physical': 60, 'quad9_21_policy_disagree': 9, 'roots': 203, 'two': 30}, 'point': {'gain': 0.06990387333898784, 'gain_FREE': 0.07244840260107435, 'gain_MA4': 0.06735934407690133, 'incremental': 0.011014984450098953, 'root_net': 0.06911506926774102, 'whole_net_FREE': 0.0747907831495618, 'whole_net_MA4': 0.06986358495900483}} |
| JOINT | {'counts': {'buy': 75, 'changed': 44, 'harm': 2, 'help': 4, 'one': 1, 'physical': 148, 'quad9_21_policy_disagree': 3, 'roots': 203, 'two': 74}, 'point': {'gain': 0.05728724908114221, 'gain_FREE': 0.05647441334464235, 'gain_MA4': 0.05810008481764207, 'incremental': -0.002371783997738188, 'root_net': 0.05572830081990388, 'whole_net_FREE': 0.05832654792196776, 'whole_net_MA4': 0.06005400056545096}} |
| PAIR | {'counts': {'buy': 75, 'changed': 44, 'harm': 2, 'help': 4, 'one': 0, 'physical': 149, 'quad9_21_policy_disagree': 3, 'roots': 203, 'two': 75}, 'point': {'gain': 0.05728724908114221, 'gain_FREE': 0.05647441334464235, 'gain_MA4': 0.05810008481764207, 'incremental': -0.0023768730562623614, 'root_net': 0.05572321176137971, 'whole_net_FREE': 0.05832145886344359, 'whole_net_MA4': 0.06004891150692679}} |
| RAW | {'counts': {'buy': 6, 'changed': 4, 'harm': 0, 'help': 0, 'one': 0, 'physical': 12, 'quad9_21_policy_disagree': 3, 'roots': 203, 'two': 6}, 'point': {'gain': 0.05810008481764207, 'gain_FREE': 0.060644614079728584, 'gain_MA4': 0.05555555555555555, 'incremental': -0.00016850438224484026, 'root_net': 0.05793158043539723, 'whole_net_FREE': 0.06416284987277356, 'whole_net_MA4': 0.05914305908962399}} |
| SINGLE | {'counts': {'buy': 17, 'changed': 8, 'harm': 1, 'help': 0, 'one': 17, 'physical': 17, 'quad9_21_policy_disagree': 1, 'roots': 203, 'two': 0}, 'point': {'gain': 0.04884082555838281, 'gain_FREE': 0.051385354820469326, 'gain_MA4': 0.046296296296296294, 'incremental': -0.009426350014136272, 'root_net': 0.048673734803505786, 'whole_net_FREE': 0.054812411648289525, 'whole_net_MA4': 0.04981806615776081}} |

Independent replay summary: {'max_marginal_error': 9.988676552552533e-13, 'max_mean_error': 9.52064815873399e-13, 'projection': {'OK': 203}, 'roots': 203}

### LOCALTEST

IPF: {'examples': [{'actual': [0.0, -0.5, 0.0], 'base': 2, 'choice': 2, 'id': 611, 'net': 0.0021167050596020923, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 2, 'choice': 1, 'id': 612, 'net': 0.0010643522881938925, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, -0.5], 'base': 0, 'choice': 1, 'id': 614, 'net': 0.0031648938181493254, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 2, 'choice': 1, 'id': 617, 'net': 0.0008012214821868507, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 1, 'choice': 1, 'id': 618, 'net': 0.0016417472904568233, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 0, 'choice': 0, 'id': 621, 'net': 4.545447306964542e-05, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 1.0, 0.0], 'base': 0, 'choice': 0, 'id': 627, 'net': 0.012299326623834227, 'op': 7, 'source': 'NEW'}, {'actual': [0.0, 0.0, 0.0], 'base': 1, 'choice': 2, 'id': 629, 'net': 0.0008297078872396228, 'op': 7, 'source': 'NEW'}], 'ipf': {'OK': 112, 'iterations': 3943, 'max_iter': 50, 'min_slack': 0.7591218519362647}, 'max_marginal_error': 9.958700530887654e-13, 'quadrature_errors': {'RAW:full:15-21': 5.430969880085008e-05, 'RAW:full:9-21': 0.00015296312247908058, 'RES:common:15-21': 0.0001636960104585746, 'RES:common:9-21': 0.0002179683939381085, 'RES:diff:15-21': 0.00018622902482050806, 'RES:diff:9-21': 0.00031956689289010763, 'RES:full:15-21': 0.0001237681239337242, 'RES:full:9-21': 0.0002837247237997831, 'RES:single:15-21': 0.00016440455326464324, 'RES:single:9-21': 0.00024789217461524543}}

| mode | metrics |
|---|---|
| PRIOR | {'counts': {'roots': 112}, 'point': {'brier': 0.35383001713765877, 'kl_reference': 0.041593319626209435, 'nll': 0.9518351683544065, 'oracle_regret': 0.02678571428571428}} |
| RAW:full | {'counts': {'above_price': 5, 'changed': 49, 'harm': 1, 'help': 1, 'other_target': 7, 'pairs': 224}, 'point': {'always_net': -0.0039821428571428525, 'conditional_nll': 9100.205300056832, 'evsi': 0.0014263741073834244, 'fish': 0.0003137298859154809, 'max_martingale': 3.2464336774395974e-11, 'mi': 0.02088176953463299, 'null_nll': 9070.290848302435, 'observation_nll': 9098.15549556053, 'posterior_brier': 0.3556995482521632, 'posterior_nll': 3.0016396646559067, 'smooth': 0.000301307002888597}} |
| RES:common | {'counts': {'above_price': 3, 'changed': 46, 'harm': 0, 'help': 0, 'other_target': 3, 'pairs': 224}, 'point': {'always_net': -0.003982142857142851, 'conditional_nll': -1.2289407714214922, 'evsi': 0.000873448678110807, 'fish': 0.0002838295766262339, 'max_compression_violation': 0, 'max_martingale': 1.0375272863072382e-10, 'mi': 0.01835639370424457, 'null_nll': -1.1945932576369112, 'observation_nll': -1.1999518114395107, 'posterior_brier': 0.3452848371588052, 'posterior_nll': 0.9228462083724247, 'smooth': 0.0002686726969148649}} |
| RES:diff | {'counts': {'above_price': 24, 'changed': 58, 'harm': 2, 'help': 2, 'other_target': 6, 'pairs': 224}, 'point': {'always_net': -0.0039821428571428525, 'conditional_nll': 6792.684245727394, 'evsi': 0.0016463614567432039, 'fish': 0.0002503839718261926, 'max_compression_violation': 2.831938715913446e-06, 'max_martingale': 1.7704020194297954e-10, 'mi': 0.01229438873958762, 'null_nll': 6723.7263599950165, 'observation_nll': 6792.460645652379, 'posterior_brier': 0.35769180926981076, 'posterior_nll': 1.1754352433727975, 'smooth': 0.00024224648588689308}} |
| RES:full | {'counts': {'above_price': 49, 'changed': 77, 'harm': 1, 'help': 2, 'other_target': 6, 'pairs': 224}, 'point': {'always_net': -0.0017499999999999935, 'conditional_nll': 7182.613007025145, 'evsi': 0.002510595258943792, 'fish': 0.0004912879303492387, 'max_martingale': 1.1635487018324397e-10, 'mi': 0.021663288887126084, 'null_nll': 7134.187138318356, 'observation_nll': 7181.2866677398015, 'posterior_brier': 0.3540576261504395, 'posterior_nll': 2.2781744536931154, 'smooth': 0.0004683812256468258}} |
| RES:single | {'counts': {'above_price': 15, 'changed': 27, 'harm': 0, 'help': 0, 'other_target': 4, 'pairs': 224}, 'point': {'always_net': -0.001999999999999997, 'conditional_nll': -1.9122963669030706, 'evsi': 0.0006002054769883569, 'fish': 0.0001535124147044594, 'max_compression_violation': 0, 'max_martingale': 1.0388835625096959e-10, 'mi': 0.010101653981133538, 'null_nll': -1.8944157705497653, 'observation_nll': -1.8988339348072163, 'posterior_brier': 0.34996804855694336, 'posterior_nll': 0.9383727362585527, 'smooth': 0.000146388094655178}} |

| policy | local actual forced outcomes / costs |
|---|---|
| C0 | {'counts': {'buy': 0, 'changed': 0, 'harm': 0, 'help': 0, 'one': 0, 'physical': 0, 'quad9_21_policy_disagree': 0, 'roots': 112, 'two': 0}, 'point': {'gain': 0.03571428571428571, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.03571428571428571, 'incremental': 0.0, 'root_net': 0.03571428571428571, 'whole_net_FREE': 0.03892857142857143, 'whole_net_MA4': 0.03883928571428572}} |
| COMMON | {'counts': {'buy': 2, 'changed': 0, 'harm': 0, 'help': 0, 'one': 0, 'physical': 4, 'quad9_21_policy_disagree': 0, 'roots': 112, 'two': 2}, 'point': {'gain': 0.03571428571428571, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.03571428571428571, 'incremental': -7.142857142857142e-05, 'root_net': 0.03564285714285714, 'whole_net_FREE': 0.03885714285714287, 'whole_net_MA4': 0.038767857142857146}} |
| DIFF | {'counts': {'buy': 23, 'changed': 11, 'harm': 1, 'help': 1, 'one': 0, 'physical': 46, 'quad9_21_policy_disagree': 4, 'roots': 112, 'two': 23}, 'point': {'gain': 0.03571428571428571, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.03571428571428571, 'incremental': -0.0008214285714285705, 'root_net': 0.034892857142857135, 'whole_net_FREE': 0.037660714285714283, 'whole_net_MA4': 0.037839285714285714}} |
| JOINT | {'counts': {'buy': 48, 'changed': 29, 'harm': 1, 'help': 2, 'one': 1, 'physical': 95, 'quad9_21_policy_disagree': 1, 'roots': 112, 'two': 47}, 'point': {'gain': 0.040178571428571425, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.04464285714285714, 'incremental': 0.0027678571428571444, 'root_net': 0.038482142857142854, 'whole_net_FREE': 0.036517857142857144, 'whole_net_MA4': 0.045446428571428575}} |
| PAIR | {'counts': {'buy': 47, 'changed': 29, 'harm': 1, 'help': 2, 'one': 0, 'physical': 94, 'quad9_21_policy_disagree': 1, 'roots': 112, 'two': 47}, 'point': {'gain': 0.040178571428571425, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.04464285714285714, 'incremental': 0.002785714285714287, 'root_net': 0.0385, 'whole_net_FREE': 0.03653571428571429, 'whole_net_MA4': 0.04546428571428572}} |
| RAW | {'counts': {'buy': 4, 'changed': 3, 'harm': 0, 'help': 0, 'one': 0, 'physical': 8, 'quad9_21_policy_disagree': 0, 'roots': 112, 'two': 4}, 'point': {'gain': 0.03571428571428571, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.03571428571428571, 'incremental': -0.00014285714285714284, 'root_net': 0.035571428571428566, 'whole_net_FREE': 0.038785714285714284, 'whole_net_MA4': 0.038696428571428576}} |
| SINGLE | {'counts': {'buy': 13, 'changed': 4, 'harm': 0, 'help': 0, 'one': 13, 'physical': 13, 'quad9_21_policy_disagree': 0, 'roots': 112, 'two': 0}, 'point': {'gain': 0.03571428571428571, 'gain_FREE': 0.03571428571428571, 'gain_MA4': 0.03571428571428571, 'incremental': -0.00023214285714285717, 'root_net': 0.035482142857142844, 'whole_net_FREE': 0.038607142857142854, 'whole_net_MA4': 0.03851785714285713}} |

Independent replay summary: {'max_marginal_error': 9.95759030786303e-13, 'max_mean_error': 1.0901834990306725e-12, 'projection': {'OK': 112}, 'roots': 112}

## Actual paired arena

Each arm plays against identical evaluator baseline, never directly vs another Quartz arm. Utility is actual mean score minus .002 times actual Q NN evaluations per game; paired differences aggregate trajectory-dependent costs. Cluster bootstrap by opening family; one-sided 95% lower bound for benefit.

### MAIN

{'episodes': 336, 'games': 3360, 'logical': 182355, 'moves': 22178, 'physical': 182354}

| Policy | Score | NN saving | CPU saving | Utility |
|---|---:|---:|---:|---:|
| FREE | 0.80059524 | 0.89400133 | 0.88128100 | 0.78729167 |
| MA4 | 0.79464286 | 0.89388006 | 0.88481433 | 0.78175595 |
| O71 | 0.81250000 | 0.90420417 | 0.88753030 | 0.80252976 |
| C0 | 0.81250000 | 0.90420417 | 0.87805461 | 0.80252976 |
| SINGLE | 0.81250000 | 0.90258959 | 0.86801277 | 0.80252976 |
| PAIR | 0.80952381 | 0.89056239 | 0.83872052 | 0.79846429 |
| DIFF | 0.81547619 | 0.89772357 | 0.86740842 | 0.80475000 |
| COMMON | 0.81547619 | 0.90395612 | 0.87475331 | 0.80547024 |
| RAW | 0.81845238 | 0.90335709 | 0.85599962 | 0.80837500 |
| JOINT | 0.80952381 | 0.89068171 | 0.84756241 | 0.79850000 |

| Contrast | Utility difference | one-sided lower95 | benefit |
|---|---:|---:|---|
| C0-MA4 | 0.02077381 | 0.00889881 | True |
| C0-O71 | 0.00000000 | 0.00000000 | False |
| JOINT-C0 | -0.00402976 | -0.01310714 | False |
| JOINT-FREE | 0.01120833 | -0.00106548 | False |
| JOINT-MA4 | 0.01674405 | 0.00137500 | True |
| JOINT-O71 | -0.00402976 | -0.01310714 | False |
| MA4-FREE | -0.00553571 | -0.02026786 | False |
| O71-MA4 | 0.02077381 | 0.00889881 | True |
| PAIR-C0 | -0.00406548 | -0.01313690 | False |
| PAIR-COMMON | -0.00700595 | -0.01644643 | False |
| PAIR-DIFF | -0.00628571 | -0.01288095 | False |
| PAIR-RAW | -0.00991071 | -0.01911310 | False |
| PAIR-SINGLE | -0.00406548 | -0.01313095 | False |
| SINGLE-C0 | 0.00000000 | -0.00016071 | False |

Primary promotion: {'JOINT-C0': False, 'PAIR-COMMON': False, 'PAIR-DIFF': False, 'PAIR-RAW': False, 'PAIR-SINGLE': False}

### ARCHIVE

{'episodes': 72, 'games': 720, 'logical': 40344, 'moves': 4719, 'physical': 40343}

| Policy | Score | NN saving | CPU saving | Utility |
|---|---:|---:|---:|---:|
| FREE | 0.76388889 | 0.89353670 | 0.87762093 | 0.74930556 |
| MA4 | 0.80555556 | 0.89246514 | 0.88594969 | 0.79069444 |
| O71 | 0.81944444 | 0.90179840 | 0.88992434 | 0.80916667 |
| C0 | 0.81944444 | 0.90179840 | 0.88693789 | 0.80916667 |
| SINGLE | 0.81944444 | 0.89963658 | 0.85789577 | 0.80902778 |
| PAIR | 0.81944444 | 0.88918297 | 0.84195690 | 0.80819444 |
| DIFF | 0.81944444 | 0.89489108 | 0.87572745 | 0.80855556 |
| COMMON | 0.80555556 | 0.89554563 | 0.84997375 | 0.79458333 |
| RAW | 0.80555556 | 0.89266245 | 0.84120048 | 0.79438889 |
| JOINT | 0.81944444 | 0.88890935 | 0.82993249 | 0.80816667 |

| Contrast | Utility difference | one-sided lower95 | benefit |
|---|---:|---:|---|
| C0-MA4 | 0.01847222 | -0.02319444 | False |
| C0-O71 | 0.00000000 | 0.00000000 | False |
| JOINT-C0 | -0.00100000 | -0.00144444 | False |
| JOINT-FREE | 0.05886111 | 0.01711111 | True |
| JOINT-MA4 | 0.01747222 | -0.02436111 | False |
| JOINT-O71 | -0.00100000 | -0.00144444 | False |
| MA4-FREE | 0.04138889 | -0.00055556 | False |
| O71-MA4 | 0.01847222 | -0.02319444 | False |
| PAIR-C0 | -0.00097222 | -0.00141667 | False |
| PAIR-COMMON | 0.01361111 | -0.00105556 | False |
| PAIR-DIFF | -0.00036111 | -0.00055556 | False |
| PAIR-RAW | 0.01380556 | -0.00105556 | False |
| PAIR-SINGLE | -0.00083333 | -0.00119444 | False |
| SINGLE-C0 | -0.00013889 | -0.00063889 | False |

Primary promotion: {'JOINT-C0': False, 'PAIR-COMMON': False, 'PAIR-DIFF': False, 'PAIR-RAW': False, 'PAIR-SINGLE': False}

### NOVEL

{'episodes': 72, 'games': 720, 'logical': 45686, 'moves': 4926, 'physical': 45686}

| Policy | Score | NN saving | CPU saving | Utility |
|---|---:|---:|---:|---:|
| FREE | 0.81944444 | 0.90240951 | 0.89666650 | 0.80583333 |
| MA4 | 0.75000000 | 0.89632327 | 0.89115030 | 0.73583333 |
| O71 | 0.88888889 | 0.91568805 | 0.89662720 | 0.87819444 |
| C0 | 0.88888889 | 0.91568805 | 0.90208768 | 0.87819444 |
| SINGLE | 0.88888889 | 0.91498299 | 0.89812902 | 0.87852778 |
| PAIR | 0.87500000 | 0.90326121 | 0.83801560 | 0.86288889 |
| DIFF | 0.87500000 | 0.90870815 | 0.88817088 | 0.86336111 |
| COMMON | 0.88888889 | 0.91525006 | 0.88939920 | 0.87813889 |
| RAW | 0.88888889 | 0.91530253 | 0.87298396 | 0.87822222 |
| JOINT | 0.87500000 | 0.90326121 | 0.85134536 | 0.86288889 |

| Contrast | Utility difference | one-sided lower95 | benefit |
|---|---:|---:|---|
| C0-MA4 | 0.14236111 | 0.07097222 | True |
| C0-O71 | 0.00000000 | 0.00000000 | False |
| JOINT-C0 | -0.01530556 | -0.04300000 | False |
| JOINT-FREE | 0.05705556 | 0.00075000 | True |
| JOINT-MA4 | 0.12705556 | 0.04405556 | True |
| JOINT-O71 | -0.01530556 | -0.04300000 | False |
| MA4-FREE | -0.07000000 | -0.11236111 | False |
| O71-MA4 | 0.14236111 | 0.07097222 | True |
| PAIR-C0 | -0.01530556 | -0.04300000 | False |
| PAIR-COMMON | -0.01525000 | -0.04294444 | False |
| PAIR-DIFF | -0.00047222 | -0.00141667 | False |
| PAIR-RAW | -0.01533333 | -0.04297222 | False |
| PAIR-SINGLE | -0.01563889 | -0.04333333 | False |
| SINGLE-C0 | 0.00033333 | -0.00008333 | False |

Primary promotion: {'JOINT-C0': False, 'PAIR-COMMON': False, 'PAIR-DIFF': False, 'PAIR-RAW': False, 'PAIR-SINGLE': False}

### TRANSFER

{'episodes': 72, 'games': 720, 'logical': 36778, 'moves': 4514, 'physical': 36776}

| Policy | Score | NN saving | CPU saving | Utility |
|---|---:|---:|---:|---:|
| FREE | 0.79166667 | 0.89734300 | 0.88973164 | 0.77944444 |
| MA4 | 0.79166667 | 0.90023334 | 0.89583555 | 0.77958333 |
| O71 | 0.84722222 | 0.91484518 | 0.90532844 | 0.83888889 |
| C0 | 0.84722222 | 0.91484518 | 0.89110650 | 0.83888889 |
| SINGLE | 0.84722222 | 0.91304820 | 0.89682178 | 0.83872222 |
| PAIR | 0.84722222 | 0.90227872 | 0.86963213 | 0.83727778 |
| DIFF | 0.84722222 | 0.90651261 | 0.87558512 | 0.83808333 |
| COMMON | 0.84722222 | 0.91257439 | 0.89424578 | 0.83866667 |
| RAW | 0.84722222 | 0.91143899 | 0.87119144 | 0.83855556 |
| JOINT | 0.84722222 | 0.90227872 | 0.82337065 | 0.83727778 |

| Contrast | Utility difference | one-sided lower95 | benefit |
|---|---:|---:|---|
| C0-MA4 | 0.05930556 | 0.01722222 | True |
| C0-O71 | 0.00000000 | 0.00000000 | False |
| JOINT-C0 | -0.00161111 | -0.00247222 | False |
| JOINT-FREE | 0.05783333 | 0.01563889 | True |
| JOINT-MA4 | 0.05769444 | 0.01544444 | True |
| JOINT-O71 | -0.00161111 | -0.00247222 | False |
| MA4-FREE | 0.00013889 | -0.07000000 | False |
| O71-MA4 | 0.05930556 | 0.01722222 | True |
| PAIR-C0 | -0.00161111 | -0.00247222 | False |
| PAIR-COMMON | -0.00138889 | -0.00219444 | False |
| PAIR-DIFF | -0.00080556 | -0.00150000 | False |
| PAIR-RAW | -0.00127778 | -0.00211111 | False |
| PAIR-SINGLE | -0.00144444 | -0.00227778 | False |
| SINGLE-C0 | -0.00016667 | -0.00027778 | False |

Primary promotion: {'JOINT-C0': False, 'PAIR-COMMON': False, 'PAIR-DIFF': False, 'PAIR-RAW': False, 'PAIR-SINGLE': False}

## Mechanism

C0/O71 exact matched histories and actual cost: {'better': 0, 'bought_no_action_change': 0, 'buy': 0, 'common_actual_physical_delta': 0, 'common_extra_physical_delta': 0, 'common_op_disagreement': 0, 'common_q_roots': 1830, 'common_roots': 3479, 'delta_both_physical': 0, 'delta_score2': 0, 'eligible': 418, 'episodes': 552, 'fallback': 128, 'one': 0, 'physical': 0, 'resident': 546, 'same_history': 552, 'switch': 452, 'two': 0, 'worse': 0}.
JOINT vs C0: {'better': 2, 'bought_no_action_change': 75, 'buy': 175, 'common_actual_physical_delta': 279, 'common_extra_physical_delta': 279, 'common_op_disagreement': 141, 'common_q_roots': 1483, 'common_roots': 2782, 'cross_target_change': 10, 'delta_both_physical': -140, 'delta_score2': -4, 'eligible': 410, 'episodes': 552, 'fallback': 131, 'first_divergence': 85, 'one': 2, 'physical': 347, 'resident': 541, 'same_history': 467, 'switch': 406, 'two': 173, 'worse': 4}. Cross-target switches possible; no general score/utility benefit. The actual 347 extra purchased visits and common-prefix marginal 279 are different from whole-game cost changes.

## Frozen tail / quadrature diagnostic

Scope: post-fit, frozen model, no tuning; first eligible root per seed/arm/panel in lock order.

CAL:RAW:5: {'conditional_nll': -7.31073011974807, 'mahalanobis2_gt25': 15, 'mahalanobis2_max': 183.83923119559967, 'n': 203, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'MAIN', 'id': 281, 'mahalanobis2': 183.83923119559967, 'mean': [0.023348701470244697, -2.2253832841504635e-05], 'nll': 83.01777385054977, 'posterior_nll': 1.3475605144688956, 'sd': [0.0919372860131482, 0.00023605045654687942], 'signal': [-0.20783424377441406, -0.003195837140083299], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.21124115483600453}, {'d': [4, 4], 'domain': 'MAIN', 'id': 199, 'mahalanobis2': 144.29406144660766, 'mean': [0.001353197224862675, -8.77166062960073e-05], 'nll': 63.245188976053775, 'posterior_nll': 5.812689046825533, 'sd': [0.0919372860131482, 0.00023605045654687942], 'signal': [-0.2064620405435562, 0.002662450075149536], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.16092923403576026}, {'d': [-4, 0], 'domain': 'MAIN', 'id': 318, 'mahalanobis2': 89.30237823392571, 'mean': [-0.04354624783158892, 1.223368749004649e-05], 'nll': 35.7493473697128, 'posterior_nll': 3.500676474981425, 'sd': [0.0919372860131482, 0.00023605045654687942], 'signal': [-0.28678078949451447, -0.002161160111427307], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.09096526048272978}], 'top3_weighted_contribution': 0.4631356493544946}

CAL:RAW:6: {'conditional_nll': -3.3838195824368063, 'mahalanobis2_gt25': 9, 'mahalanobis2_max': 35.328564655537924, 'n': 203, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'MAIN', 'id': 90, 'mahalanobis2': 35.328564655537924, 'mean': [-0.08277800574647544, -0.12369527145169142], 'nll': 13.292641288032222, 'posterior_nll': 0.313644425018996, 'sd': [0.04980922222024089, 0.050705791099526235], 'signal': [-0.32187947630882263, -0.11779594421386719], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.03382351472781736}, {'d': [0, 0], 'domain': 'MAIN', 'id': 282, 'mahalanobis2': 34.97525846343359, 'mean': [-0.08644112407653771, -0.11909622911460589], 'nll': 13.115988191980062, 'posterior_nll': 0.2166104564463236, 'sd': [0.04980922222024089, 0.050705791099526235], 'signal': [-0.32001519203186035, -0.12057635188102722], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.03337401575567446}, {'d': [0, 0], 'domain': 'MAIN', 'id': 281, 'mahalanobis2': 34.11690660279981, 'mean': [-0.09035610431943533, -0.11372705962252151], 'nll': 12.686812261663164, 'posterior_nll': 0.21893419848225723, 'sd': [0.04980922222024089, 0.050705791099526235], 'signal': [-0.3205893412232399, -0.11595093458890915], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.03228196504239991}], 'top3_weighted_contribution': 0.09947949552589173}

CAL:RES:5: {'conditional_nll': -7.222733590843747, 'mahalanobis2_gt25': 7, 'mahalanobis2_max': 169.4443303219219, 'n': 203, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'MAIN', 'id': 315, 'mahalanobis2': 169.4443303219219, 'mean': [0.05358723082182973, 0.00013956307053304972], 'nll': 76.04734391478497, 'posterior_nll': 1.6548196457103472, 'sd': [0.10257482838796442, 0.0002727650698340787], 'signal': [-0.1674395613372326, 0.0036810003221035004], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.19350469189512717}, {'d': [0, 0], 'domain': 'MAIN', 'id': 281, 'mahalanobis2': 109.27273420165794, 'mean': [0.22767007342765344, 0.0002123404619855906], 'nll': 45.961545854652975, 'posterior_nll': 0.21073248493915028, 'sd': [0.10257482838796442, 0.0002727650698340787], 'signal': [0.2264941036701203, -0.002557739615440327], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.11695049835789562}, {'d': [4, 4], 'domain': 'MAIN', 'id': 199, 'mahalanobis2': 92.79362320267796, 'mean': [0.2006889541273697, 0.0001796609368798345], 'nll': 37.72199035516299, 'posterior_nll': 6.039174528227804, 'sd': [0.10257482838796442, 0.0002727650698340787], 'signal': [0.22862485051155093, 0.002714470028877286], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.09598470828285748}], 'top3_weighted_contribution': 0.40643989853588025}

CAL:RES:6: {'conditional_nll': -4.117516391353676, 'mahalanobis2_gt25': 0, 'mahalanobis2_max': 20.490815756785558, 'n': 203, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'MAIN', 'id': 213, 'mahalanobis2': 20.490815756785558, 'mean': [0.04244923206089734, -0.04038574446321328], 'nll': 5.438125800491339, 'posterior_nll': 1.2188452315653038, 'sd': [0.05270092208259707, 0.05070579109952624], 'signal': [-0.1853584609925747, 0.1842520572245121], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.013837470230257862}, {'d': [0, 0], 'domain': 'MAIN', 'id': 212, 'mahalanobis2': 20.00557465222744, 'mean': [0.041047338327693965, -0.03873302810897899], 'nll': 5.19550524821229, 'posterior_nll': 1.2051840317022506, 'sd': [0.05270092208259707, 0.05070579109952624], 'signal': [-0.18533212319016457, 0.18230685964226723], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.013220115135400229}, {'d': [0, 0], 'domain': 'MAIN', 'id': 196, 'mahalanobis2': 19.907816786537623, 'mean': [0.041449666648780414, -0.03786364233390723], 'nll': 5.146626315367375, 'posterior_nll': 0.9715758108059998, 'sd': [0.05270092208259707, 0.05070579109952624], 'signal': [-0.1822917591780424, 0.1840656716376543], 'underflow': False, 'weight': 0.002544529262086514, 'weighted_nll': 0.013095741260476784}], 'top3_weighted_contribution': 0.040153326626134876}

LOCALTEST:RAW:5: {'conditional_nll': 18203.963660107176, 'mahalanobis2_gt25': 1, 'mahalanobis2_max': 4079611.958364494, 'n': 112, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'TRANSFER', 'id': 626, 'mahalanobis2': 4079611.958364494, 'mean': [0.051466236815696106, 4.235849280592017e-06], 'nll': 2039797.0773404997, 'posterior_nll': 464.8950726632029, 'sd': [0.0919372860131482, 0.00023605045654687942], 'signal': [0.5240633189678192, -0.4759366810321808], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': 18212.47390482589}, {'d': [0, 0], 'domain': 'TRANSFER', 'id': 664, 'mahalanobis2': 4.752700104402357, 'mean': [0.023942982169724215, 2.5910786501045316e-05], 'nll': -6.525491695048877, 'posterior_nll': 0.21716701908432068, 'sd': [0.0919372860131482, 0.00023605045654687942], 'signal': [0.07097780331969261, -0.0004666857421398163], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.05826331870579354}, {'d': [0, 0], 'domain': 'TRANSFER', 'id': 663, 'mahalanobis2': 3.3251096388193004, 'mean': [0.01884889691450387, 2.3301003808551733e-05], 'nll': -7.239286927840406, 'posterior_nll': 0.20611807581569153, 'sd': [0.0919372860131482, 0.00023605045654687942], 'signal': [0.07179808244109154, -0.00037674978375434875], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.06463649042714648}], 'top3_weighted_contribution': 18212.351005016757}

LOCALTEST:RAW:6: {'conditional_nll': -3.5530599935179, 'mahalanobis2_gt25': 1, 'mahalanobis2_max': 111.12116077838525, 'n': 112, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'TRANSFER', 'id': 626, 'mahalanobis2': 111.12116077838525, 'mean': [0.0455157982971183, -0.005946202669297229], 'nll': 51.18893934945591, 'posterior_nll': 0.002571330356452909, 'sd': [0.04980922222024089, 0.050705791099526235], 'signal': [0.5240177307277918, -0.4759822692722082], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': 0.45704410133442774}, {'d': [0, -4], 'domain': 'TRANSFER', 'id': 632, 'mahalanobis2': 2.4829657935615503, 'mean': [-0.04884081612022181, -6.96060923080694e-05], 'nll': -3.1301581429559633, 'posterior_nll': 3.965875075142537, 'sd': [0.04980922222024089, 0.050705791099526235], 'signal': [0.00826060026884079, -0.0788908377289772], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.027947840562106814}, {'d': [2, 2], 'domain': 'TRANSFER', 'id': 647, 'mahalanobis2': 2.0474084809946738, 'mean': [-0.03619966016150067, -0.009070155976953764], 'nll': -3.3479367992394025, 'posterior_nll': 4.394664898674089, 'sd': [0.04980922222024089, 0.050705791099526235], 'signal': [-0.008505478501319885, -0.07934727519750595], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.029892292850351807}], 'top3_weighted_contribution': 0.3992039679219691}

LOCALTEST:RES:5: {'conditional_nll': 14369.358091498178, 'mahalanobis2_gt25': 1, 'mahalanobis2_max': 3220587.849228713, 'n': 112, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'TRANSFER', 'id': 626, 'mahalanobis2': 3220587.849228713, 'mean': [0.04979128088663149, 4.1959538944029334e-05], 'nll': 1610285.2497931104, 'posterior_nll': 304.16485268599354, 'sd': [0.10257482838796442, 0.0002727650698340787], 'signal': [0.5155301378108561, -0.4759342079050839], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': 14377.54687315277}, {'d': [0, 0], 'domain': 'TRANSFER', 'id': 664, 'mahalanobis2': 3.012353729887847, 'mean': [0.07467322743468237, 9.612026167087608e-05], 'nll': -7.168644381232073, 'posterior_nll': 0.15583982561714826, 'sd': [0.10257482838796442, 0.0002727650698340787], 'signal': [0.15746765583753586, -0.00036309659481048584], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.06400575340385779}, {'d': [0, -4], 'domain': 'TRANSFER', 'id': 632, 'mahalanobis2': 2.2089464525197253, 'mean': [0.007501885964622183, 0.00013936580063468948], 'nll': -7.570348019916133, 'posterior_nll': 3.8437896507472127, 'sd': [0.10257482838796442, 0.0002727650698340787], 'signal': [0.15802131220698357, 0.00010746344923973083], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.06759239303496546}], 'top3_weighted_contribution': 14377.415275006331}

LOCALTEST:RES:6: {'conditional_nll': -4.132077447895524, 'mahalanobis2_gt25': 1, 'mahalanobis2_max': 88.9940951123564, 'n': 112, 'posterior_underflow': 0, 'top3': [{'d': [0, 0], 'domain': 'TRANSFER', 'id': 626, 'mahalanobis2': 88.9940951123564, 'mean': [0.04380311867839013, -0.0059462026692972325], 'nll': 39.68976547827673, 'posterior_nll': 0.004477752853212257, 'sd': [0.05270092208259707, 0.05070579109952624], 'signal': [0.5154820764437318, -0.4759822692722082], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': 0.35437290605604227}, {'d': [0, -4], 'domain': 'TRANSFER', 'id': 632, 'mahalanobis2': 2.4164528556260922, 'mean': [0.007292914071679544, -6.960609230806985e-05], 'nll': -3.599055650088384, 'posterior_nll': 3.9314629537794525, 'sd': [0.05270092208259707, 0.05070579109952624], 'signal': [0.07902301102876663, -0.0788908377289772], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.03213442544721771}, {'d': [2, 2], 'domain': 'TRANSFER', 'id': 647, 'mahalanobis2': 1.921356024938972, 'mean': [0.015377809147650528, -0.00907015597695377], 'nll': -3.8466040654319436, 'posterior_nll': 4.390774766712177, 'sd': [0.05270092208259707, 0.05070579109952624], 'signal': [0.07866368442773819, -0.07934727519750595], 'underflow': False, 'weight': 0.008928571428571428, 'weighted_nll': -0.03434467915564235}], 'top3_weighted_contribution': 0.2878938014531822}

ARCHIVE quadrature: {'disagree_15_21': 0, 'disagree_9_21': 0, 'max_net_15_21': 0.00011862980437220933, 'max_net_9_21': 0.00027755383276124174, 'n': 18}

MAIN quadrature: {'disagree_15_21': 0, 'disagree_9_21': 0, 'max_net_15_21': 0.00012808194331709755, 'max_net_9_21': 0.0002632749471159915, 'n': 42}

NOVEL quadrature: {'disagree_15_21': 0, 'disagree_9_21': 1, 'max_net_15_21': 5.1995092467429106e-05, 'max_net_9_21': 0.00018272611396525675, 'n': 18}

TRANSFER quadrature: {'disagree_15_21': 0, 'disagree_9_21': 0, 'max_net_15_21': 0.00010207768434358343, 'max_net_9_21': 0.00022293195048225106, 'n': 18}

TRANSFER root 626 dominates the op5 Gaussian loss; posterior assigns extremely small mass to the true zero-contrast atom. Continuous representation is not enough when the likelihood is overconfident under shift. Retain case; never delete from evaluation or tune on it. No exact-solver eligible root occurred; exact coverage 0 (not a passed new exact proof).

## Separate Rapfi experiment

{'counts': {'Q104': {'Bcpu_ns': 18411384295, 'Bmoves': 666, 'Bnn': 66596, 'Bwall_ns': 18314281678, 'Qcpu_ns': 14443802712, 'Qmoves': 667, 'Qnn': 47686, 'Qwall_ns': 14312990788, 'draws': 2, 'games': 32, 'losses': 15, 'moves': 1333, 'score2': 32, 'wins': 15}, 'Q96': {'Bcpu_ns': 13646570533, 'Bmoves': 549, 'Bnn': 52162, 'Bwall_ns': 13715323711, 'Qcpu_ns': 10115235888, 'Qmoves': 548, 'Qnn': 33960, 'Qwall_ns': 10226018176, 'draws': 1, 'games': 32, 'losses': 17, 'moves': 1097, 'score2': 29, 'wins': 14}}, 'lock_sha256': 'a0fd0ab7ec13410e4bb869d4220fffd010f34b00b897232e8f1459db475cd058', 'paired_delta_saving': 0.06273877410040274, 'paired_delta_score': -0.046875, 'points': {'Q104': {'cpu_saving': 0.21667227166145497, 'saving': 0.28502452479688445, 'score': 0.5}, 'Q96': {'cpu_saving': 0.25741824122445733, 'saving': 0.3477632988972872, 'score': 0.453125}}, 'proof': {'common': 376, 'edges': 333027, 'proof_queries': 1181416, 'proof_receipts': 1063, 'votes': 1947, 'wave_receipts': 1947, 'waves': 22705}, 'saving_CI': [0.04612437414908277, 0.09259227635617473], 'scope': 'exploratory fixed cap Q96 vs Q104, each vs same B128', 'score_CI': [-0.125, 0.0], 'trajectory_divergences': 7}

## Historical drift and next

See ORIGIN_WATCHDOG.md. Origin74: TRAIN-only robust Student-t or contamination-mixture observation model, calibrated scale and predictive-tail coverage; latent-free negative control; keep exact I-projection/C0. First test posterior calibration and reliability, compare costed purchase only on new family locks. Consider structured/deeper tactical evidence if robust residuals still fail. No replacement of simple-regret objective with intrinsic bonuses. Production real-time matched time, general MERGE and expert P3 unresolved.
