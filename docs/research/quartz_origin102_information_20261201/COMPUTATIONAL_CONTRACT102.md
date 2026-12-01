# Origin102 computational contract — R09

## 1. Model, inputs and projection
Use the192historical roots/238unordered pairs/115families locked in DATA_AVAILABILITY102. For each unordered pair, raw x=concat(aux_features(initial,seed,[b]),aux_features(initial,seed,[r])) in R^48. Targets Z=(R_b,Y_b-.01C_future,b,R_r,Y_r-.01C_future,r). Add swapped representation with halfweight; each canonicalfamily totals weight1 over its pairs. Three folds are sortedfamilies[i::3], all representations/checkpoints inonefamily kepttogether. No prospective outcome entersfit.

Fix alpha=2 and S=(I4+E^T W E+alpha M^T M)/(2+sumW), P=(alpha I+X^TWX)^-1, M=P X^T W Z. S is an explicitly declared regularized working predictive covariance, not an assertion of exact marginalized Student-t inference. Use symmetric64bit matrices and linear solves; Sigma(x)=(1+x^TPx)S includes new-context residual uncertainty. FULL uses S; ADD uses armprincipalblockdiag(S[:2,:2],S[2:,2:]). Means always shared. Checkpositive definiteness, finitevalues, swaps and directprojection.

Computational corollary: write t=1+x^TPx. In each covariance mode, V=t V0 and c=t c0, so a=V0^-1c0 is independent of x, s²=t(c0^T a). Precompute beta=Mell, B=MH^T, beta_post=beta-Ba. Runtime m=x^Tbeta, mO=x^TB, mplus=x^Tbeta_post+a^To. This follows directly by cancelling t, and avoids solving the same2x2system eachroot. C06 must compare compiled and direct4targetconditioning on real rows and edgefixtures.

G=s phi(abs(m)/s)-abs(m)Phi(-abs(m)/s); G=0 for s=0. Price=.02. Buy iff G>.02; equalitystops. Use stable erfc and analytic nonnegative limit, test tails/nearprice againsthighprecision. A cheapupperbound can skipaCDF onlyif it cannotchange the declaredgate. No tolerance widened tohidea mismatch.

## 2. NN information action
At k0 sort safe unresolved actions by descendingfixedNNprior thenascendingactionID. Firsttwo form ordered(b,r); no future labels or learned terminalrank enterspairselection. If fewerthan2 eligibleactions, stopatlegal safe incumbent/prior choice and recordbypass. Existing proofbypassremainsbeforeeval. Allfivecalibratedarms use the samepair andmeans. PAID_PRIOR is theunchangedOrigin101 controller, a separatehistorical comparator.

New opt-in request on research_gomoku7_origin76: information102={max_visits:2} (diagnosticmaximum4alsoallowed), with existingquartz/cache/allocation3/history_encoding/prefix87/compact90 semantics. Exclude incompatible seq92/seq93/options96/readout101/teacher controllers and rejectinvalidfields before eval. Do notchange oldrequestbehavior.

The resident root andExactCache persistwithinthisone request. Emit information102_mid with complete k0 state(history,safe,edges,bounds,geometry,incumbent,physical), accept information102_choice containing either move or actions:[a,b]. Validateentirebatch beforemutation: exactly2distinctsafeunresolvedrootactions, legalremainingbudget. Execute eachthrough existingchild.visit_path andrecordactual root-backedreturn, before/afteredgecounts,sums,paths andlogical/physicalcalls. Emit k2 andoptionallyk4 diagnostics. Stop mustpicka safelegalaction. Productionpolicybuys atmostonepair; k4diagnostics testtransport/updatesonly, notsecond-returnGaussianclaims.

Python adapter native102.Native102 extends existingresident transport andexposes information(history,seed,controller,max_visits=2). controller(snapshot) returns {move:int} or {actions:[int,int]}; adapter suppliescmd, enforcesreceipts andcapturescontrollertrace. Preserve rootboard+searchsuffix NNhistoryencoding andphysicalcacheaccounting. Root evaluationcommoncost isseparatefromadditionalcalls≤2.

Arms: CAL_PRIOR stopsusingm; FIXED_ADD/FIXED_FULL alwaysbuyadmissiblepair andusemodeposterior; KG_ADD/KG_FULL gateusingtheirmodeG thenstopusingmatchingprior/posterior. Tiealwaysb. Fixedablation equalityofobservations ischeckedonmatchedroots; laterdivergedgamehistories aredifferentdata.

## 3. External engine interleaving
Add opt-in completion102={full|early} to existingresident100requestonRapfi andgeneric binary. Legacyabsentfield keepsoldblocked b,b,r,r unchanged. Bothnewmodes useinitialguarddelta1/readoutdelta1 inprospectivegames andthenordered b,r,b,r. Earlymode pausesafterfirstb,r, computesendpointfullscores usingactualstoredW andsamefullarithmetic/clamp/oldn/w. Certifyb ifLb>=Ur, r ifLr>Ub; otherwisecomplete the exactsuffix. Fullr iffvaluer>valueb. Recordcertificateintervals,decision,executedorder,visits,calls andnonpairinvariance. Meaningfulfixturesincludezero-visits,fixedbounds,ties,δ0/.5/1,roundedstoredsumedges. ActualgamecontrolcomparesIFULL100toSEQ100; D100 isolatesoldorder,H50keepsretentionhypothesis.

## 4. Prospective design and statistics
NN24newfamilies:12early(length4),8mid(length12/16),4proofstructural. Threeexistingcheckpoints41/101/211, sixcandidatearms, two rolesandonephysicalbaseline selfmirror/checkpoint/family =>936games. Primary20families; proof4separately. Rapfi16families withfourcandidatearms plusbaseline selfmirror =>144games. Generic7lanes×8families×(4arms×2roles+1mirror)=>504games. Totalplanned1584physicalgames, subjectonlytoexplicitbeforelaunchcontractrevision, neveroutcome-basedshrinkage. BaselinesNNB32,RapfiB128,genericB32; existingrules/checkpoints/assetslocked. Excludepastcanonicalfamilies/boards includingOrigin101; nofuturewinfilter.

Genericlanes: chess,go5,go9,hex5rollout,hex5MoHex,hex7rollout,hex7MoHex. Onefamily/shard fromstart. NN3workers,Rapfi2,andgeneric6singlethreadworkers asavailableRAMallows. Freezeactualsource/model/assets/analysis beforeC06launch. Noautomaticrerunof partialshards; preserveddiagnosisrequired. Keepchess96plycensorandallotherpredeclaredhorizons. Censorpayoffbounds[-1,1], noimputed draws.

PrimaryU=Y-lambda Cown:NN/genericlambda.01,Rapfi.002. Family-levelpairedBayesianbootstrap8192commonDirichletdraws,fixedseed2026120110271. Reportpayoff,calls,CPUseparately. Tests/checkpoints/roles/replaysnotindependentfamilies. Selfmirrorhaspairedsignedpayoff0andhalftotalcost. Hexevaluatortwinsnotindependentgamepopulations.

## 5. MathHarness and evidence
FreshNNcontrasts: FIXED_FULL-CAL_PRIOR ->INFO_PAIR; FIXED_ADD-CAL_PRIOR ->PREDCODING; FIXED_FULL-FIXED_ADD ->INTERACTION. RapfiSEQ100-IFULL100 ->SEQ_CERT. Thesearecorrelatedexplorationcredits, notindependentposteriorfactors orbest-policyprobabilities. Applypreviousboundedtemperedrawmassupdate once pernewcanonicalevidenceID; per-gamelaneproposals remainseparate. Keepalloldgenes. OOFfit androotdiagnostics do notearnfreshstrengthcredit. Timingupdatescostledgeronly.

## 6. Verification and ownership
Parent ownsnewpair102.py/calibration/NNarena/analysis/sharedcontracts/weights andallGit/backup. Nativeworker ownsk47_nn.rs,newinfo102.rsifneeded,native102.py andverify_native102.py. Externalworker ownsfour_axis.rs,rapfi_k36.rs,quartz_multigame_decomp.rs,multi102.py/audit_multi102.py/rapfi102.pyandexternalverification. Nooverlappingedits. Buildserialcargo-j1 afterbothproductionpatchesready; preserveoldredAPIreceipt, runfocusedRustregressionsandactualevaltracers. OneC09freshindependentreviewofsource,data,statistics andweightdedup. Userauthorizesall20stagesandpublication; noadditionaldesignapprovalrequired.
