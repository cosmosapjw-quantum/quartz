"""Diagnostic: free target choice and actual conditional decision information; no retuning."""
from plan71 import D,T,read,sha
from audit71 import old,distribution,summary,DV
from collections import Counter,defaultdict
import json,gzip,math
def main():
    doc=read(D/'MODEL.json');md=doc['joint']
    with gzip.open(T/'DATA.json.gz','rt') as f:rows=json.load(f)
    result={}
    for sp in ('TRAIN','CAL','LOCALTEST'):
        for dom in ('ALL','MAIN','ARCHIVE','NOVEL','TRANSFER'):
            rr=[r for r in rows if r['split']==sp and (dom=='ALL' or r['domain']==dom)]
            if not rr:continue
            N=Counter((r['source'],r['domain']) for r in rr)
            for variant in ('O70','COND'):
                met=defaultdict(Counter);raw=defaultdict(Counter);diag={}
                score={5:[],6:[]};joint=Counter()
                for r in rr:
                    w=1/(len(N)*N[r['source'],r['domain']]);ts={t['op']:t for t in r['pairs']};ss={}
                    for op,t in ts.items():
                        p,L=old.distribution(doc['O70'],t['x'],op) if variant=='O70' else distribution(md,t['x'],op,'COND')
                        s=summary(p,L);ss[op]=s;y=sum(t['d'])/4;u=w/len(ts);a=met['op'+str(op)];c=raw['op'+str(op)]
                        a['mass']+=u;a['predicted_gain']+=u*s['g'];a['actual_gain']+=u*y;a['predicted_nonzero']+=u*(1-p[12]);a['actual_nonzero']+=u*(t['d']!=[0,0])
                        a['predicted_EVSI']+=u*s['evsi'];a['predicted_MI']+=u*s['mi'];a['actual_pair_net']+=u*((int(s['gz'][t['z']]>0)-int(s['g']>0))*y-t['cost']/500)
                        c['pairs']+=1;c['positive']+=y>0;c['negative']+=y<0;c['tie']+=y==0;c['prior_sign_pos']+=s['g']>0;c['posterior_sign_pos']+=s['gz'][t['z']]>0
                        c['changes']+=(s['g']>0)!=(s['gz'][t['z']]>0);c['beneficial_changes']+=(int(s['gz'][t['z']]>0)-int(s['g']>0))*y>0
                        c['harmful_changes']+=(int(s['gz'][t['z']]>0)-int(s['g']>0))*y<0
                        c['zero_evsi']+=s['evsi']<1e-14;c['evsi_above_price']+=s['evsi']>.002
                        score[op].append((s['g'],y))
                        joint[op,t['z'],t['d'][0],t['d'][1]]+=1
                    best,_,pred=max([(0,-1,0.)]+[(o,t['target'],ss[o]['g']) for o,t in ts.items()],key=lambda z:(z[2],z[0]==0,-z[1]))
                    yy=sum(ts[best]['d'])/4 if best else 0.;a=met['free'];a['mass']+=w;a['predicted_gain']+=w*pred;a['actual_gain']+=w*yy
                    c=raw['free'];c['roots']+=1;c['focus']+=best==5;c['expand']+=best==6;c['anchor']+=best==0;c['help']+=yy>0;c['harm']+=yy<0;c['tie']+=yy==0
                    if best:
                        tag='free'+str(best);c=raw[tag];a=met[tag];a['mass']+=w;a['predicted_gain']+=w*pred;a['actual_gain']+=w*yy;c['roots']+=1;c['help']+=yy>0;c['harm']+=yy<0;c['tie']+=yy==0
                for op,v in score.items():
                    pos=[s for s,y in v if y>0];neg=[s for s,y in v if y<0]
                    diag[str(op)]=dict(positive=len(pos),negative=len(neg),pair_count=len(pos)*len(neg),direction_auc=(sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg))) if pos and neg else None)
                result[sp+':'+dom+':'+variant]=dict(weighted={k:{n:x/a['mass'] for n,x in a.items() if n!='mass'} for k,a in met.items() if a['mass']},counts={k:dict(c) for k,c in raw.items()},sign_auc=diag,actual_joint={':'.join(map(str,k)):v for k,v in joint.items()})
    z=dict(scope='diagnostic only; observed fixed-continuation utility, no threshold/model change; sign AUC raw correlated pairs',model_sha256=sha(D/'MODEL.json'),groups=result)
    (T/'READOUT_DIAGNOSTIC.json').write_text(json.dumps(z,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k in ('CAL:ALL:O70','CAL:ALL:COND','LOCALTEST:ALL:O70','LOCALTEST:ALL:COND'):
        v=result[k];print(k,v['weighted'],v['counts'],v['sign_auc'],flush=True)
if __name__=='__main__':main()
