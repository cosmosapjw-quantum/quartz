#!/usr/bin/env python3
"""Finite exact checks for J1-J4; coverage is established by the separate proof."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import platform
import sympy as s


def main():
    p=argparse.ArgumentParser();p.add_argument("--output",required=True);args=p.parse_args()
    R=s.Rational;records=[]
    def record(name,condition,actual):
        ok=bool(condition);records.append(dict(name=name,passed=ok,actual=str(actual)))
        if not ok:raise AssertionError(name+": "+str(actual))
    def eq(a,b):return s.simplify(a-b)==0
    # Maximize t over a two-context p-box and finite law vertices by exact LP vertices.
    def solve_two(A):
        constraints=[
            (s.Matrix([[1,0,0]]),s.Integer(1)),
            (s.Matrix([[-1,0,0]]),s.Integer(0)),
            (s.Matrix([[0,1,0]]),s.Integer(1)),
            (s.Matrix([[0,-1,0]]),s.Integer(0)),
        ]+[(s.Matrix([[-row[0],-row[1],1]]),s.Integer(0)) for row in A.tolist()]
        feasible=[]
        for inds in combinations(range(len(constraints)),3):
            M=s.Matrix.vstack(*(constraints[i][0] for i in inds))
            if M.det()==0:continue
            x=M.inv()*s.Matrix([constraints[i][1] for i in inds])
            if all(bool((c*x)[0]<=b) for c,b in constraints):feasible.append(x)
        best=max(x[2] for x in feasible)
        return best,[x for x in feasible if x[2]==best]
    A=s.Matrix([[R(3,20),-R(1,20)],[-R(1,20),R(3,20)]])
    val,opt=solve_two(A)
    record("common_law_primal_vertex_solution",eq(val,R(1,10)),opt)
    retention=s.Matrix([1,1]);gains=A*retention
    record("common_law_primal_witness",gains==s.Matrix([R(1,10),R(1,10)]),gains)
    alpha=s.Matrix([[R(1,2),R(1,2)]])
    cols=alpha*A;dual=sum(max(x,0) for x in cols)
    record("common_law_dual_certificate",eq(dual,R(1,10)),cols)
    record("primal_dual_equality",eq(val,dual),(val,dual))
    rectangle=max(-sum(pv)/20 for pv in product([s.Integer(0),s.Integer(1)],repeat=2))
    record("rectangular_enlargement_zero",eq(rectangle,0),rectangle)
    q=s.symbols("q",real=True)
    mixture=q*A[0,:]+(1-q)*A[1,:]
    record("ghost_row_not_common_law",eq(sum(mixture),R(1,10)) and not eq(-R(1,10),sum(mixture)),mixture)
    single=max((A[0,:]*s.Matrix(pv))[0] for pv in product([s.Integer(0),s.Integer(1)],repeat=2))
    record("law_refinement_improves_value",single==R(3,20) and single>val,single)
    enabled=max(min(A[0,0]*p1,A[1,0]*p1) for p1 in [0,1])
    record("disabled_second_retention_changes_feasible_class",enabled==0,enabled)
    B=s.Matrix([[1,-R(1,2)],[-R(1,4),1]])
    v_rand,o_rand=solve_two(B)
    v_det=max(min(B*s.Matrix(pv)) for pv in product([s.Integer(0),s.Integer(1)],repeat=2))
    record("randomized_class_can_strictly_improve",
           v_rand==R(7,12) and v_det==R(1,2),(v_rand,v_det,o_rand))

    # Exact two-stage performance difference with terminal-only rewards.
    old={"g":s.Integer(0),"b":R(1,10)}
    new={"g":R(1,10),"b":-R(9,10)}
    Jref=old["g"];Jcand=new["b"]
    a0=old["b"]-Jref
    ag=new["g"]-old["g"];ab=new["b"]-old["b"]
    record("terminal_reward_means_have_binary_witness",
           all(eq(2*((m+1)/2)-1,m) and 0<=(m+1)/2<=1 for m in list(old.values())+list(new.values())),
           {str(m):(m+1)/2 for m in list(old.values())+list(new.values())})
    record("candidate_actual_utility_difference",Jcand-Jref==-R(9,10),Jcand-Jref)
    record("reference_occupancy_surrogate",a0+ag==R(1,5),a0+ag)
    record("candidate_occupancy_exact_identity",a0+ab==Jcand-Jref,(a0,ab))
    # Coordinates are (stage0,s), (stage1,g), (stage1,b).
    mr=s.Matrix([R(1,2),R(1,2),0]);mp=s.Matrix([R(1,2),0,R(1,2)])
    tv=sum(abs(x) for x in mp-mr)/2;span=max(a0,ag,ab)-min(a0,ag,ab)
    discrepancy=abs((Jcand-Jref)-(a0+ag))
    record("normalized_occupancy_tv",tv==R(1,2),tv)
    record("occupancy_observable_span",span==R(11,10),span)
    record("occupancy_bound_attains_equality",discrepancy==2*span*tv==R(11,10),discrepancy)
    record("absolute_continuity_fails_at_new_state",mr[2]==0 and mp[2]>0,(mr,mp))

    # Cost semantics: same incurred acquisition cancels only in a recommendation contrast.
    lam=R(1,100);sunk=5;yb,yc=1,0;cb,cc=3,7
    D=yb-yc;F=cb-cc;Z=D-lam*F
    total_contrast=(yb-lam*(sunk+cb))-(yc-lam*(sunk+cc))
    record("sunk_cost_cancels_in_recommendation",Z==total_contrast==R(26,25),Z)
    record("signed_future_cost_difference_allowed",F==-4 and sunk>=0,F)
    record("same_action_positive_probe_cost_is_not_zero", -lam*4==-R(1,25),-lam*4)
    # Pair payoff/cost covariance under two equally probable witnesses.
    dy=[s.Integer(1),-s.Integer(1)];df=[s.Integer(2),-s.Integer(2)];ll=R(1,4)
    var_y=sum(x*x for x in dy)/2;var_f=sum(x*x for x in df)/2;cov=sum(x*y for x,y in zip(dy,df))/2
    direct=sum((x-ll*y)**2 for x,y in zip(dy,df))/2
    formula=var_y+ll**2*var_f-2*ll*cov
    record("joint_payoff_cost_variance_identity",direct==formula==R(1,4),(direct,formula,cov))
    record("diagonalizing_cost_covariance_changes_variance",var_y+ll**2*var_f==R(5,4),var_y+ll**2*var_f)

    # Confidence allocation algebra; not coverage simulation.
    n=s.symbols("n",integer=True,positive=True)
    M,alpha,RR=s.symbols("M alpha R",positive=True)
    allocation=6*alpha/(s.pi**2*M*n**2)
    total=s.summation(M*allocation,(n,1,s.oo))
    record("all_stream_time_union_allocation",eq(total,alpha),total)
    radius_sq=RR**2*2/n*s.log(s.pi**2*M*n**2/(3*alpha))
    tail=2*s.exp(-n*radius_sq/(2*RR**2))
    record("hoeffding_radius_matches_allocation",eq(tail,allocation),tail)
    record("deterministic_two_R_cap",
           all(abs(x-mu)<=6 for x,mu in product([-3,3],repeat=2)),6)
    Bcap=100;bound=2+lam*Bcap
    utilities=[yy-lam*cc0 for yy,cc0 in product([-1,0,1],[0,Bcap])]
    paired=max(abs(x-y) for x,y in product(utilities,repeat=2))
    record("paired_game_bound_sharp",paired==bound==3,(min(utilities),max(utilities),paired))

    # Fidelity interval and nested intersection.
    first=(R(1,5)-R(1,10)-R(1,20),R(1,5)+R(1,10)+R(1,20))
    second=(R(1,4)-R(1,20),R(1,4)+R(1,20))
    joined=(max(first[0],second[0]),min(first[1],second[1]))
    record("fidelity_bias_expanded_interval",first==(R(1,20),R(7,20)),first)
    record("past_interval_intersection_nested",joined==(R(1,5),R(3,10)) and first[0]<=joined[0]<=joined[1]<=first[1],joined)
    target=R(1,4)
    record("common_target_in_nested_intersection",joined[0]<=target<=joined[1],target)
    record("persistent_bias_nonzero_width_at_zero_noise",2*R(1,20)==R(1,10),R(1,10))
    incompatible=(max(joined[0],R(2,5)),min(joined[1],R(1,2)))
    record("empty_intersection_detected",incompatible[0]>incompatible[1],incompatible)

    # Strict decision gap and tie boundary.
    estimate=[R(7,10),R(1,2)];err=[R(1,10),R(1,10)]
    low=estimate[0]-err[0];high=estimate[1]+err[1]
    record("boundary_gap_is_not_strict_certificate",low==high and not bool(low>high),(low,high))
    tie=[low,high]
    record("boundary_can_realize_true_tie",tie[0]==tie[1] and all(abs(t-e)<=v for t,e,v in zip(tie,estimate,err)),tie)
    small=[R(9,100),R(9,100)]
    record("strict_gap_certifies_interval_order",estimate[0]-small[0]>estimate[1]+small[1],(estimate,small))
    numeric_winner=True;enabled=False
    record("numeric_gap_does_not_restore_enabledness",not (numeric_winner and enabled),enabled)

    out={"status":"exact_finite_assertions_verified","assertion_count":len(records),"records":records,
         "software":{"python":platform.python_version(),"sympy":s.__version__},
         "non_claims":["No confidence coverage simulation or actual Quartz run","Universal coverage follows the stated martingale proof, not finite checks","No observed source performance is inferred from fixtures"]}
    path=Path(args.output);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"status":out["status"],"assertion_count":len(records)}))


if __name__=="__main__":
    main()
