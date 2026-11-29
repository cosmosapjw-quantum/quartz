"""Exact finite tests of Origin90 theory. No engine-performance assertion."""
from fractions import Fraction as F
from itertools import product
import random, json, hashlib, platform
from pathlib import Path

PRICE = F(1,100)

def values(P, costs, terminal, policy):
    H,S=len(P),len(terminal)
    V=[None]*(H+1); V[H]=terminal[:]
    for t in range(H-1,-1,-1):
        V[t]=[-PRICE*costs[t][s][policy[t][s]]+
              sum(P[t][s][policy[t][s]][j]*V[t+1][j] for j in range(S))
              for s in range(S)]
    return V

def check(P, costs, terminal, pi, rho, initial):
    vp=values(P,costs,terminal,pi); vr=values(P,costs,terminal,rho)
    H,S=len(P),len(terminal); occupancy=initial[:]; rhs=F(0)
    for t in range(H):
        nxt=[F(0)]*S
        for s in range(S):
            a=rho[t][s]
            advantage=-PRICE*costs[t][s][a]+sum(P[t][s][a][j]*vp[t+1][j] for j in range(S))-vp[t][s]
            rhs+=occupancy[s]*advantage
            for j in range(S):nxt[j]+=occupancy[s]*P[t][s][a][j]
        occupancy=nxt
    lhs=sum(initial[s]*(vr[0][s]-vp[0][s]) for s in range(S))
    assert lhs==rhs,(lhs,rhs)
    # Dual identity: baseline occupancy, target continuation. Independently iterate.
    occupancy=initial[:];dual=F(0)
    for t in range(H):
        nxt=[F(0)]*S
        for s in range(S):
            a=pi[t][s]
            qpi=-PRICE*costs[t][s][a]+sum(P[t][s][a][j]*vr[t+1][j] for j in range(S))
            dual+=occupancy[s]*(vr[t][s]-qpi)
            for j in range(S):nxt[j]+=occupancy[s]*P[t][s][a][j]
        occupancy=nxt
    assert lhs==dual,(lhs,dual)
    return lhs

def fixture(rng,H,S):
    def prob():
        z=[rng.randrange(1,6) for _ in range(S)]; return [F(x,sum(z)) for x in z]
    P=[[[prob() for _ in range(2)] for _ in range(S)] for _ in range(H)]
    costs=[[[rng.randrange(6) for _ in range(2)] for _ in range(S)] for _ in range(H)]
    terminal=[F(rng.randrange(-1,2)) for _ in range(S)]
    return P,costs,terminal,prob()

def main():
    rng=random.Random(90); n=0
    P,c,T,i=fixture(rng,2,2)
    policies=[list(map(list,(x[:2],x[2:]))) for x in product(range(2),repeat=4)]
    for pi in policies:
        for rho in policies:check(P,c,T,pi,rho,i);n+=1
    for H in range(1,5):
        for S in range(2,5):
            for rep in range(8):
                P,c,T,i=fixture(rng,H,S)
                pi=[[rng.randrange(2) for _ in range(S)] for _ in range(H)]
                rho=[[rng.randrange(2) for _ in range(S)] for _ in range(H)]
                check(P,c,T,pi,rho,i);n+=1
    # Root stop -> L, rescue -> R, additional root cost 1.
    # Baseline continuation values L=0,R=1; C0 values L=R=0.
    geom_gain=F(1)-PRICE; c0_gain=-PRICE
    assert geom_gain>0 and c0_gain<0
    # Same statewise advantages, different root distributions.
    assert F(9,10)*1+F(1,10)*(-1)==F(4,5)
    assert F(1,10)*1+F(9,10)*(-1)==-F(4,5)
    # Dirichlet posterior exact mean variance by second moments.
    posterior_cases=0; evpi_cases=0
    for _ in range(100):
        alpha=[F(rng.randrange(1,20),2) for _ in range(5)]
        A=sum(alpha);p=[x/A for x in alpha]
        z=[F(rng.randrange(-210,211),100) for _ in range(5)]
        m=sum(a*b for a,b in zip(p,z))
        second=sum(z[j]*z[k]*alpha[j]*(alpha[k]+(j==k))/(A*(A+1)) for j in range(5) for k in range(5))
        v=(sum(a*b*b for a,b in zip(p,z))-m*m)/(A+1)
        assert second-m*m==v and v>=0;posterior_cases+=1
        updated=[(A*m+x)/(A+1) for x in z]
        evsi=sum(pj*max(F(0),mj) for pj,mj in zip(p,updated))-max(F(0),m)
        assert sum(pj*mj for pj,mj in zip(p,updated))==m and evsi>=0;evpi_cases+=1
    out=dict(assertion_tested="Both exact finite-horizon performance-difference identities; exact Dirichlet moments and one-family EVSI convexity on specified fixtures", status="completed", seed=90, arithmetic="fractions.Fraction", exhaustive_policy_pairs=256, randomized_rational_mdp_pairs=96, forward_pdl_cases=n, reverse_pdl_cases=n, dirichlet_moment_cases=posterior_cases, evsi_nonnegative_cases=evpi_cases, counterexamples={"GEOM_continuation_gain":str(geom_gain),"C0_continuation_gain":str(c0_gain),"deployment_occupancy_gain":"4/5","screen_occupancy_gain":"-4/5"}, python=platform.python_version(), source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), claim_scope="Finite exact fixtures verify implementation of identities, not empirical Quartz improvement or universal statistical calibration.")
    dest=Path(__file__).with_name('theory90_checks.json');dest.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
