from paths100 import *
import statistics as st
def main():
 a=read(D/'MAIN_ANALYSIS100.json');m=read(D/'MULTIAUDIT100.json');w=read(D/'WEIGHT_UPDATE100.json')
 lines=['# C07 prospective results','',
 'Status: implementation-verified trajectories and receipts; exploratory scientific evidence. All planned770 matches executed:759terminal and11chess horizon-censored. Total9734played plies and326446physical evaluator calls in games. Root diagnostics/build/timing calls are separate. NN12families ×3checkpoints remain12statistical clusters; Rapfi12. Multigame has4families in chess/Go5/Hex5 and2 in Go9/Hex7. Hex evaluators share family designs and are never pooled.','',
 'Utility U=Y−lambda C uses signed payoff Y and own physical calls. Display score=(Y+1)/2. lambdaNN=.01,Rapfi=.002,allmulti=.01. Censor utility bounds use realized cost up to the frozen horizon; future cost is unobserved. They are not full-completion cost bounds. One baseline selfmirror provides both seats with exactly zero averaged payoff.','']
 for lane,z in a['lanes'].items():
  lines+=['## '+lane,'','|Arm|W–D–L|Score|Own calls/game|Calls/move|CPU ms/game|Net U|','|---|---:|---:|---:|---:|---:|---:|']
  for arm,v in z['arms'].items():
   x=v['summary'];lines.append(f"|{arm}|{x['W']}–{x['D']}–{x['L']}|{x['score']:.6f}|{x['own_calls']:.6f}|{x['calls_per_move']:.6f}|{x['cpu_ms']:.4f}|{x['net']:.6f}|")
  lines+=['','Baseline W/D/L counts are logical seats of one physical selfmirror per family/checkpoint, not twice as many independent games.','']
 lines+=['## Seven multigame lanes','','|Lane|Arm|Terminal W/D/L; censored|Own calls/game|Mean ΔU bound vs B32 mirror|','|---|---|---|---:|---|']
 for lane,z in m['lanes'].items():
  for arm,v in z['arms'].items():
   o=v['outcomes'];c=st.mean(x['candidate_paired_cost'] for x in v['families']);lo,hi=v['mean_utility_delta_bounds']
   lines.append(f"|{lane}|{arm}|{o.get('win',0)}/{o.get('draw',0)}/{o.get('loss',0)};{o.get('censored',0)}|{c:.3f}|[{lo:.6f},{hi:.6f}]|")
 lines+=['','## Interpretation and decisions','',
 'NN: the trio each changed one loss to one win relative to GEOM:59/72 versus58/72. All score gain comes from the same opening job0 and checkpoint211. PC_ADD and PC_JOINT add no observed score benefit over PAID_PRIOR. Their reported empirical-support Bayesian-bootstrap lower score bounds must not be treated as unseen-family evidence; zero observed negative support produces that feature. Controller CPU increased despite zero same-history extra evaluator calls. Keep the current compact GEOM as runtime control; the paid-prior heads are opt-in research candidates, not a default strength upgrade.','',
 'Rapfi: D100 and GUARD99 are exact same-path/call implementations in24 games and459roots. The new constant delta0.5 worsened mean cost-adjusted outcome versus the guard by0.254167; its family Bayesian-bootstrap95% interval is[-0.640224,-0.068369]. It is retained as a negative result and future state-conditional mutation ingredient, not promoted. D100 versus Q64 mean net gain0.07525 has interval[-0.074618,0.225043].','',
 'Multigame:44 D100/GUARD99 role pairs have identical histories, roots, calls and inner work. Go9 all22games terminated after857plies/28184calls with empty engine stderr, passing beyond the previously reproduced accumulation failure. D50 and BROAD4 have game-dependent tradeoffs; Go9 BROAD4 net−1.9925 while some Hex means are positive. All2/4family pilots remain too small for strength/NI certification. Chess11censors retain payoff bounds, and baseline zero-sum cancellation tightens them without guessing outcomes.','',
 'Bayesian inference: the main analysis uses5000 Dirichlet(1) family-weight draws; the multigame audit, frozen separately before outcomes, uses8192. Both share draws for paired arm contrasts within their analysis. The generic5000 wording in WEIGHT_UPDATE_PLAN100 was broader than the actual frozen multigame code; see ANALYSIS_PROTOCOL100.md. These are empirical-support posterior summaries, not calibrated frequentist guarantees, multiplicity-adjusted discoveries, or a full prior over unseen families. All prespecified arms are retained.','',
 'MathHarness: new evidence locks assimilated exactly once. PAID_ALL and PREDCODING added to the16384-slot bank; matched PAID_PRIOR−GEOM,PC_ADD−PAID_PRIOR,PC_JOINT−PC_ADD associate with PAID_ALL,PREDCODING,INTERACTION respectively. Other invariant genes receive zero fresh contrast credit. Proposal policies remain separated by evaluator/game/size; D100/GUARD99 are one semantic policy. Adding genes changes old normalized multiplicities even without negative evidence, so compare raw masses as well.','',
 'New bank: '+json.dumps(w['new_bank'],sort_keys=True), '',
 'No fixed model was refit from these arena outcomes. No original P2/A1 noninferiority claim or biological FEP/IIT claim is established. C08 measured timing and C09 independent review remain separate evidence gates.','',
 'Inputs: '+json.dumps({f:sha(D/f) for f in ['MAIN_ANALYSIS100.json','MULTIAUDIT100.json','WEIGHT_UPDATE100.json']},sort_keys=True)]
 (D/'RESULTS100.md').write_text('\n'.join(lines)+'\n')
 print('RESULTS100',sha(D/'RESULTS100.md'))
if __name__=='__main__':main()
