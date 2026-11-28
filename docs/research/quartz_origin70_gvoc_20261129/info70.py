"""Independent information-geometric inequality and channel-ablation diagnostics."""
from plan70 import D,T,read,sha
from audit70 import distribution,summary
from collections import Counter,defaultdict
import math,json,gzip,statistics
def main():
    md=read(D/'MODEL.json')['joint']
    with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
    groups={};n=0
    for split in ('TRAIN','CAL','LOCALTEST'):
        rr=[r for r in rows if r['split']==split];N=Counter(r['domain'] for r in rr)
        for op in (0,5,6):
            pairs=[(t,1/(len(N)*N[r['domain']]*len(r['pairs']))) for r in rr for t in r['pairs'] if not op or t['op']==op]
            ws=sum(w for t,w in pairs);c=Counter();sums=Counter();err=[]
            for t,w in pairs:
                w/=ws;p,L=distribution(md,t['x'],t['op']);s=summary(p,L);n+=1
                # EVSI= (E |g_z|-|g|)/2 <= E |g_z-g|/2 <= sqrt(Var)/2.
                # |u^T(p_z-p)|<=||p_z-p||_1<=sqrt(2 KL); Jensen implies sqrt(MI/2).
                assert s['evsi']<=math.sqrt(s['var'])/2+1e-12
                assert s['evsi']<=math.sqrt(max(0,s['mi'])/2)+1e-12
                c['pairs']+=1;c['zero_hard_evsi']+=s['evsi']<1e-14;c['positive_soft']+=s['smooth']>1e-14
                c['negative_rob_evsi']+=s['rob_evsi']< -1e-14;c['negative_coinfo']+=s['coinfo']< -1e-14;c['positive_coinfo']+=s['coinfo']>1e-14
                c['pair_hard_price_positive']+=s['evsi']>.002;c['pair_fish_price_positive']+=s['fish']>.002;c['pair_epistemic_price_positive']+=s['evsi']+.02*s['mi']>.002
                c['no_hard_value_but_epistemic_buy']+=s['evsi']<1e-14 and .02*s['mi']>.002
                c['posterior_switch_boundary_crosses']+=min(s['gz'])<0<max(s['gz'])
                c['rob_boundary_crosses']+=min(s['rz'])<0<max(s['rz'])
                c['joint_labels_opposite']+=t['d'][0]*t['d'][1]<0
                # Relative deviation only when exact soft gain appreciable.
                if s['smooth']>1e-8:err.append(abs(s['fish']-s['smooth'])/s['smooth'])
                for k in ('evsi','fish','smooth','mi','fisher_kl','coinfo','rob_evsi'):sums[k]+=w*s[k]
                sums['evsi_sqrt_var_bound']+=w*math.sqrt(s['var'])/2;sums['evsi_mi_bound']+=w*math.sqrt(max(0,s['mi'])/2)
                sums['fish_error_abs']+=w*abs(s['fish']-s['smooth']);sums['fisher_kl_error_abs']+=w*abs(s['fisher_kl']-s['mi'])
            groups[f'{split}:{op or "ALL"}']=dict(counts=dict(c),weighted_means=dict(sums),median_relative_fish_error=statistics.median(err) if err else None,max_relative_fish_error=max(err,default=None))
    z=dict(scope='empirical conditional-channel model, observational co-information only, pairwise purchase diagnostic not full policy',checks=n,groups=groups,model_sha256=sha(D/'MODEL.json'))
    (T/'INFO_DIAGNOSTIC.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k in ('CAL:ALL','LOCALTEST:ALL'):print(k,groups[k],flush=True)
    print('EVSI inequalities checked',n)
if __name__=='__main__':main()
