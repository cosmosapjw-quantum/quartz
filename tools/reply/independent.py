"""Replay the first three held-out positions per predictor, without engine calls.

Usage: python tools/reply/independent.py MAIN RESULTS > independent.json
The native transcript logs root IDs but only ranks and leaf values for replies.
Every reply is re-evaluated with scalar rules and a NumPy float64 network.
Where available a separately rebuilt float32 table resolves near ties. A
mismatch outside score-tied groups is an error. Exact reply IDs cannot be
certified from ranks and values alone. No search statistics are recomputed.
"""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import numpy as np
try:
    import torch
except ImportError:
    torch=None
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'depth'))
from rules import _five, _othello, _start

K=3
ATOL=2e-5
RANK_TOL=2e-6


def require(condition, *context):
    if not condition:
        raise AssertionError(context)


def legal(n, board, side):
    if n==8:
        return _othello(board, side)
    return {k:() for k,color in enumerate(board) if not color}


def play(n, board, side, move, options):
    require(move in options, 'illegal move', move)
    child=board.copy()
    if move<n*n:
        child[move]=side
        for x in options[move]:
            child[x]=side
    if n==15 and _five(child,move):
        return child,{},side
    replies=legal(n,child,-side)
    if replies:
        return child,replies,None
    diff=sum(child) if n==8 else 0
    return child,replies,(diff>0)-(diff<0)


def pattern_map(n):
    # Build geometrically, without reading a native index map or feature table.
    padded=np.pad(np.arange(n*n).reshape(n,n),4,constant_values=n*n)
    axes=[]
    for dr,dc in ((1,0),(0,1),(1,1),(1,-1)):
        offsets=[]
        for t in (-4,-3,-2,-1,1,2,3,4):
            y,x=4+t*dr,4+t*dc
            offsets.append(padded[y:y+n,x:x+n].reshape(-1))
        axes.append(np.array(offsets).T)
    return np.concatenate([np.stack(axes,axis=1),np.full((1,4,8),n*n)])


def encode(boards,side,indices):
    relative=np.asarray(boards,dtype=np.int8)*side
    cells=np.where(relative<0,2,relative).astype(np.int32)
    cells=np.pad(cells,((0,0),(0,1)),constant_values=3)
    return cells[:,indices] @ (4**np.arange(8,dtype=np.int32))


class Predictor:
    def __init__(self,fit,n):
        self.indices=pattern_map(n)
        self.p={k:np.array(a,dtype=np.float64).ravel() for k,a in fit['weights'].items()}
        p=self.p
        digits=(np.arange(65536)[:,None]//(4**np.arange(8)))%4
        x=np.eye(4)[digits][:,:,1:]
        z=x.reshape(-1,24) @ p['encoder.0.weight'].reshape(24,24).T+p['encoder.0.bias']
        z=z/(1+np.exp(-z))
        h=np.tanh(z @ p['encoder.2.weight'].reshape(8,24).T+p['encoder.2.bias'])
        self.table=(h+h[digits[:,::-1] @ (4**np.arange(8))])/2
        self.native=None
        self.max_logit=0.
        if torch is not None:
            # Precision cross-check only. All leaf values use the separate float64 path.
            t={k:torch.tensor(a,dtype=torch.float32) for k,a in fit['weights'].items()}
            f=torch.nn.functional
            tx=torch.tensor(np.stack([x,x[:,::-1]],axis=1).reshape(-1,2,24),dtype=torch.float32)
            tx=f.silu(f.linear(tx,t['encoder.0.weight'],t['encoder.0.bias']))
            ht=f.linear(tx,t['encoder.2.weight'],t['encoder.2.bias']).tanh().mean(1).numpy()
            params=['direct.weight','variance.weight','direct.bias','variance.bias']
            packed=np.concatenate([p[k] for k in params]+[ht.ravel()]).astype('<f4').tobytes()
            if hashlib.sha256(packed).hexdigest()==fit['model']:
                self.native=ht
        self.fp={k:a.astype(np.float32) for k,a in p.items()}

    def order(self,b,side,actions):
        keys=np.array(sorted(actions),dtype=int)
        code=encode([b],side,self.indices[keys])[0]
        h=self.table[code]
        direct=h.mean(1) @ self.p['direct.weight'] + self.p['direct.bias']
        e=(h-(h.sum(1,keepdims=True)-h)/3)**2
        corrected=direct+e.mean(1) @ self.p['variance.weight']+self.p['variance.bias']
        if self.native is not None:
            # Match the specified single-precision addition order for ranking only.
            v=self.native[code]
            d=np.full(len(keys),self.fp['direct.bias'][0],np.float32)
            r=np.full(len(keys),self.fp['variance.bias'][0],np.float32)
            for j in range(8):
                a=v[:,:,j].T
                u=(a[0]+a[1]+a[2]+a[3])*np.float32(.25)
                d+=u*self.fp['direct.weight'][j]
                var=np.zeros_like(u)
                for w in a:
                    q=(w-u)*np.float32(4/3)
                    var+=q*q
                r+=var*(np.float32(.25)*self.fp['variance.weight'][j])
            r+=d
            err=float(max(abs(d-direct).max(),abs(r-corrected).max()))
            require(err<=ATOL,'encoder discrepancy',err)
            self.max_logit=max(self.max_logit,err)
        else:
            d,r=direct,corrected
        order=np.argsort(-d,kind='stable')
        return keys[order],d[order],r[order],direct[order]

    def value(self,n,board,side,actions,keys):
        # 'side' makes the opponent's reply. Leaf values face the original mover.
        vals=np.empty(len(keys))
        positions,valid,live=[],[],[]
        for rank,k in enumerate(keys):
            child,nexts,winner=play(n,board,side,int(k),actions)
            if winner is not None:
                vals[rank]=-side*winner
            else:
                positions.append(child)
                mask=np.zeros(n*n+1,dtype=bool)
                mask[list(nexts)]=True
                valid.append(mask)
                live.append(rank)
        if live:
            code=encode(positions,-side,self.indices)
            # Linear direct head commutes with the mean over directions.
            d=(self.table @ self.p['direct.weight'])[code].mean(2)+self.p['direct.bias']
            maxima=np.where(valid,d,-np.inf).max(1)
            vals[live]=np.tanh(maxima/2)
        return vals


def audit(row,n,net,counts,err,location):
    def check(label,x,y):
        a,b=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
        require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all(),location,label)
        delta=float(np.max(np.abs(a-b),initial=0.))
        err[label]=max(delta,err.get(label,0.))
        require(delta<=ATOL,location,label,delta)

    b,side=_start(n),1
    options=legal(n,b,side)
    require(8<=len(row['moves'])<=31,location,'opening length')
    for move in row['moves']:
        b,options,winner=play(n,b,side,move,options)
        require(winner is None,'premature terminal',location)
        side=-side
    roots,rd,_,_=net.order(b,side,options)
    ids=[a['key'] for a in row['v']]
    require(len(ids)==len(set(ids))==min(4,len(roots)),location,'root count')
    for i,a in enumerate(row['v']):
        key=a['key']
        if key!=roots[i]:
            require(key in options and abs(rd[i]-rd[list(roots).index(key)])<=RANK_TOL,
                    location,'unexpected root order')
            counts['root_rank_ambiguities']+=1
        counts['root_candidates']+=1
        child,actions,winner=play(n,b,side,key,options)
        require(len(actions)==a['total']==len(a['values']),location,'reply count')
        if winner is not None:
            counts['terminal_roots']+=1
            check('terminal',[a['w'],a['proposed']],[side*winner]*2)
            continue
        keys,d,r,raw=net.order(child,-side,actions)
        vals=net.value(n,child,-side,actions,keys)
        logged=np.asarray(a['values'],float)
        counts['replies']+=len(keys)
        check('all_min',vals.min(),logged.min())
        check('logged_w',logged[:4].min(),a['w'])
        j=a['j']
        require(type(j) is int,location,'invalid nominee rank')
        if len(keys)>4:
            check('direct_head',raw[[0,3,4]],a['head'])
            h1,h4,h5=np.asarray(a['head'],dtype=np.float32)
            feature=2*int(i==0)+int(h1-h5>np.float32(2)*(h1-h4))
            require(a['c']==feature,location,'coarse bin',feature,a['c'])
            require(4<=j<min(12,len(keys)),location,'nominee out of range')
            check('logged_proposed',logged[j],a['proposed'])
            best=4+int(np.argmax(r[4:12]))
            counts['nominations']+=1
        else:
            require(j==0,location,'unexpected nominee')
            check('logged_proposed',a['proposed'],a['w'])
            best=0

        # Ranks, not reply IDs, are recorded. Compare every value in rank order first.
        # A reordering is admitted only within a nearly tied direct-score block.
        mismatch=abs(vals-logged)>ATOL
        if mismatch.any():
            counts['reply_order_ambiguities']+=1
            start=0
            while start<len(d):
                stop=start+1
                while stop<len(d) and d[start]-d[stop]<=RANK_TOL:
                    stop+=1
                check('within_block',np.sort(vals[start:stop]),np.sort(logged[start:stop]))
                start=stop
        else:
            check('ranked_values',vals,logged)
        if mismatch[:4].any() and len(keys)>4 and d[3]-d[4]<=RANK_TOL:
            counts['w_ambiguous']+=1
        else:
            check('w',vals[:4].min(),a['w'])
        if j!=best:
            # Any reported winner must be attainable in its own direct tie block.
            # Candidates safely inside the fifth-to-twelfth pool must be beaten.
            top=float(np.max(r[np.abs(d-d[j])<=RANK_TOL]))
            stable=d<d[3]-RANK_TOL
            if len(d)>12:
                stable &= d>d[12]+RANK_TOL
            if stable.any():
                require(top+RANK_TOL>=float(np.max(r[stable])),
                        location,'corrected nomination mismatch',j,best)
            counts['nominee_rank_ambiguities']+=1
        if best!=j or (j and mismatch[j]):
            counts['proposed_ambiguous']+=1
        else:
            check('proposed',vals[best] if best else vals[:4].min(),a['proposed'])


def run(main,results):
    if torch is not None:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
    with gzip.open(main/'fits.jsonl.gz','rt') as f:
        fits=list(map(json.loads,f))
    require(len(fits)==16 and len({(r['game'],r['seed']) for r in fits})==16,'fit count')
    counts=dict.fromkeys('positions root_candidates terminal_roots replies nominations hash_verified_tables root_rank_ambiguities reply_order_ambiguities nominee_rank_ambiguities w_ambiguous proposed_ambiguous'.split(),0)
    err={}
    for fit in sorted(fits,key=lambda a:(a['game'],a['seed'])):
        g,s=fit['game'],fit['seed']
        require(g in ('g15','o8') and s in range(291201,291209),'unknown predictor')
        n=15 if g=='g15' else 8
        net=Predictor(fit,n)
        counts['hash_verified_tables']+=int(net.native is not None)
        with gzip.open(results/f'{g}-{s}-reference.jsonl.gz','rt') as f:
            rows=list(itertools.islice(map(json.loads,f),K))
        require(len(rows)==K,'short reference',g,s)
        for i,row in enumerate(rows):
            audit(row,n,net,counts,err,(g,s,i))
            counts['positions']+=1
        if net.native is not None:
            err['fp32_vs_fp64_logits']=max(err.get('fp32_vs_fp64_logits',0.),net.max_logit)
    counts['w_verified']=counts['root_candidates']-counts['w_ambiguous']
    counts['proposed_verified']=counts['root_candidates']-counts['proposed_ambiguous']
    counts['all_min_verified']=counts['root_candidates']-counts['terminal_roots']
    return dict(first_per_fit=K,atol=ATOL,rank_tolerance=RANK_TOL,counts=counts,
                max_abs_error=err,scope='scalar rule replay and independent float64 leaf values, rank-only receipts, no MCTS replay')


if __name__=='__main__':
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
