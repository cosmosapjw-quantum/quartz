"""Project the fixed Origin100 objective; no fit or source mutation."""
from paths101 import *
import numpy as np

def main():
    raw=read(P100/'NN_MODELS100.json')
    projected=[]
    for name in ('PAID_PRIOR','PC_ADD','PC_JOINT'):
        m=raw[name]
        assert m['spec']=={'features':'CORE','gate':'DIAG_LCB'}
        v=np.array([1.,-.16])
        heads=[]
        for k in ('0','1','2','4'):
            z=m['read'][k]
            if z is None:
                heads.append(None)
                continue
            M,P,S=[np.asarray(z[x],float) for x in ('M','P','S')]
            S=np.diag(np.diag(S))
            heads.append(dict(beta=(M@v).tolist(),p=P.tolist(),rho=float(v@S@v)))
        a=m['aux']
        projected.append(dict(name=name,kind=len(projected),aux=dict(coef=a['coef'],p=a['P'],residual_variance=a['residual_variance']),read=heads))
    write(D/'PROJECTED101.json',projected)
    write(D/'PROJECTION101.json',dict(source=str(P100/'NN_MODELS100.json'),source_sha256=sha(P100/'NN_MODELS100.json'),reference_module_sha256=sha(P100/'neural100.py'),projection_source_sha256=sha(Path(__file__)),projected_sha256=sha(D/'PROJECTED101.json'),utility_vector=[1.,-.16],gate='DIAG_LCB',scope='algebraic projection of fixed model; P/S production values not symmetrized; no training'))
    print('PROJECTED101',sha(D/'PROJECTED101.json'))
if __name__=='__main__':main()
