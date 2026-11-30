"""Reference computations for Origin94, not a calibrated Quartz model.

All utilities use signed terminal payoff minus price * own physical NN calls.
No function converts a fitted residual to a uniform certificate.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from math import erfc, exp, isfinite, pi, sqrt, log, log1p, fsum
from typing import Callable, Hashable, Iterable

import numpy as np


def hurdle_advantage(p_change, conditional_net_gain, incremental_calls, price):
    """One optional acquisition followed by a fixed downstream policy.

    Valid only if identical decoded actions imply identical downstream laws.
    Cost is unconditional on change and contains this acquisition, not sunk cost.
    """
    if not (0 <= p_change <= 1 and incremental_calls >= 0 and price >= 0):
        raise ValueError("Invalid probability, incremental cost, or price")
    return p_change * conditional_net_gain - price * incremental_calls


def selection_corrected_probability(q_selected, changed_acceptance, same_acceptance):
    """Invert a known, outcome-only case/control selection mechanism.

    In a context stratum, inclusion is independent of the label given change.
    Natural all-prefix exposure is preferred; unknown inclusion is an error.
    """
    q, r1, r0 = q_selected, changed_acceptance, same_acceptance
    if not (0 <= q <= 1 and 0 < r1 <= 1 and 0 < r0 <= 1):
        raise ValueError("Both inclusion probabilities must be known and positive")
    return q * r0 / (r1 * (1 - q) + q * r0)


def stable_two_action_kg(delta: float, tau: float) -> float:
    """Gaussian two-action KG, stable in the nonnegative tail.

    A quadrature representation avoids subtractive cancellation for |delta|/tau
    >= 8. It uses scipy's positive quadrature integrand and returns 0 only on
    representable underflow. This is a float estimator, not an enclosure.
    """
    if not (isfinite(delta) and isfinite(tau)) or tau < 0:
        raise ValueError("Finite delta and nonnegative finite tau required")
    if tau == 0:
        return 0.0
    z = abs(delta) / tau
    phi = exp(-0.5 * z * z) / sqrt(2 * pi)
    if z < 8:
        return max(0.0, tau * (phi - z * erfc(z / sqrt(2)) / 2))
    if phi == 0:
        return 0.0
    from scipy.integrate import quad
    # phi(z)-z Phi(-z) = phi(z) int_0^inf t exp(-z*t-t^2/2) dt.
    integral = quad(lambda u: u * exp(-u - u*u/(2*z*z)), 0, np.inf,
                    epsabs=1e-13, epsrel=1e-13)[0] / (z*z)
    return tau * phi * integral


def contrast_projection(cov_targets, cov_observation, cross_cov, compression,
                        contrast, tolerance=1e-9, rank_tolerance=1e-12):
    """Numerical Gaussian projection on one variance-standardized support.

    The rank tolerance is relative to standardized eigen/singular values.
    This is a floating support approximation, not an exact-support certificate.
    Exactly zero marginal variance requires exactly zero cross covariance.
    """
    D,S,C,T=map(lambda x:np.asarray(x,dtype=float),
                (cov_targets,cov_observation,cross_cov,compression))
    v=np.asarray(contrast,dtype=float)
    if D.ndim!=2 or S.ndim!=2 or D.shape[0]!=D.shape[1] or S.shape[0]!=S.shape[1]:
        raise ValueError("Square target and observation covariances required")
    k,n=D.shape[0],S.shape[0]
    if C.shape!=(k,n) or T.ndim!=2 or T.shape[1]!=n or v.shape!=(k,):
        raise ValueError("Covariance/compression/contrast dimensions disagree")
    if not all(np.all(np.isfinite(x)) for x in (D,S,C,T,v)):
        raise ValueError("Nonfinite covariance input")
    if not (0 < rank_tolerance < 1 and 0 < tolerance < 1):
        raise ValueError("Invalid numerical tolerances")
    joint=np.block([[D,C],[C.T,S]])
    diag=np.diag(joint)
    if np.any(diag<0):
        raise ValueError("Negative marginal variance")
    zero=diag==0
    if np.any(joint[zero,:]!=0) or np.any(joint[:,zero]!=0):
        raise ValueError("Zero variance requires zero joint covariance row")
    scale=np.sqrt(diag);safe=np.where(scale>0,scale,1.)
    corr=joint/safe[:,None]/safe[None,:]
    if not np.allclose(corr,corr.T,atol=tolerance,rtol=0):
        raise ValueError("Standardized joint covariance is not symmetric")
    corr=(corr+corr.T)/2
    if np.linalg.eigvalsh(corr).min() < -tolerance:
        raise ValueError("Standardized joint covariance is not PSD")
    Sn=corr[k:,k:];Cn=corr[:k,k:]
    eig,U=np.linalg.eigh(Sn)
    threshold=rank_tolerance*max(0.,float(eig.max(initial=0.)))
    keep=eig>threshold
    discarded_cross=float(np.linalg.norm(Cn@U[:,~keep]))
    if discarded_cross>tolerance:
        raise ValueError("Target covariance outside declared numerical observation support")
    Uk=U[:,keep];lam=eig[keep]
    G=scale[:k,None]*(Cn@Uk/np.sqrt(lam))
    # Both full and compressed projections use exactly the same latent support.
    Tscale=np.max(np.abs(T),axis=1,initial=0.)
    Tn=T/np.where(Tscale>0,Tscale,1.)[:,None]
    B=(Tn*scale[k:])@Uk*np.sqrt(lam)
    rownorm=np.linalg.norm(B,axis=1)
    B=B/np.where(rownorm>0,rownorm,1.)[:,None]
    if B.size:
        _,sing,Vh=np.linalg.svd(B,full_matrices=False)
        ckeep=sing>rank_tolerance*float(sing.max(initial=0.))
        Q=Vh[ckeep,:].T
    else:
        Q=np.zeros((len(lam),0))
    projected=G@Q
    residual=G-projected@Q.T
    E=residual@residual.T
    full=G@G.T;compressed=projected@projected.T
    loss=max(0.,float(v@E@v))
    return {"lost_innovation_matrix":E.tolist(),"lost_net_innovation":loss,
            "tau_full":sqrt(max(0.,float(v@full@v))),
            "tau_compressed":sqrt(max(0.,float(v@compressed@v))),
            "kg_loss_bound":sqrt(loss/(2*pi)),
            "numerical_rank_tolerance":rank_tolerance,
            "standardized_psd_tolerance":tolerance,
            "observation_rank":int(keep.sum()),"compressed_rank":Q.shape[1],
            "discarded_standardized_cross_norm":discarded_cross,
            "evidence":"floating_projection_on_declared_standardized_support"}


@dataclass(frozen=True)
class Outcome:
    probability: F
    next_state: Hashable
    physical_calls: F


def finite_bellman(horizon: int, initial: Hashable,
                   stops: Callable[[int, Hashable], dict[str,F]],
                   acquisitions: Callable[[int, Hashable], dict[str,Iterable[Outcome]]],
                   price: F):
    """Exact rational DP on a finite information-state model.

    A joint outcome carries both next information and realized cost; their
    dependence is retained. State must already contain every budget/belief
    coordinate used by later decisions. Every state must allow a stop.
    """
    if horizon < 0 or price < 0:
        raise ValueError("Invalid horizon or price")
    cache, decisions = {}, {}
    def value(stage, state):
        key = (stage, state)
        if key in cache:
            return cache[key]
        options = dict(stops(stage, state))
        if not options:
            raise ValueError("The declared always-STOP model requires a stop")
        if stage < horizon:
            for label, stream in acquisitions(stage, state).items():
                rows = list(stream)
                if label in options:
                    raise ValueError("Acquisition/stop labels must be distinct")
                if sum(r.probability for r in rows) != 1:
                    raise ValueError("Transition probabilities must sum exactly to 1")
                if any(r.probability < 0 or r.physical_calls < 0 for r in rows):
                    raise ValueError("Negative probability/calls")
                options[label] = sum(r.probability * (
                    value(stage+1,r.next_state)-price*r.physical_calls) for r in rows)
        winner = max(options, key=options.get)
        cache[key], decisions[key] = options[winner], winner
        return cache[key]
    return value(0,initial), cache, decisions


def posterior_law(prior, likelihood):
    """Finite common-witness Bayesian update; no rowwise law recombination."""
    prior, likelihood = tuple(prior), tuple(likelihood)
    if len(prior) != len(likelihood) or sum(prior) != 1:
        raise ValueError("Prior must be normalized")
    if any(x < 0 for x in prior+likelihood):
        raise ValueError("Negative input")
    p = tuple(x*y for x,y in zip(prior,likelihood))
    z = sum(p)
    if z == 0:
        raise ValueError("Impossible observation under the declared law")
    return tuple(x/z for x in p)


def finite_connection_bound(stop_errors, kernel_value_defects):
    """Backward E recurrence. Unknown inputs remain unknown, not zero."""
    if len(stop_errors) != len(kernel_value_defects)+1:
        raise ValueError("H+1 stop errors and H defects required")
    if any(v is None for v in tuple(stop_errors)+tuple(kernel_value_defects)):
        return None
    if any(v < 0 for v in tuple(stop_errors)+tuple(kernel_value_defects)):
        raise ValueError("Bounds must be nonnegative")
    values = [stop_errors[-1]]
    for eps, eta in zip(stop_errors[-2::-1],kernel_value_defects[::-1]):
        values.append(max(eps, eta+values[-1]))
    return tuple(reversed(values))


def posterior_net_lower(mean_payoff, mean_future_calls, covariance, price, kappa):
    """Lower score of uncertain *conditional means*, not outcome standard dev.

    If the supplied covariance is the posterior covariance of those means,
    the score is a posterior credible bound under the stated Gaussian model.
    A frequentist/uniform game guarantee is not returned.
    """
    cov=np.asarray(covariance,dtype=float)
    if cov.shape!=(2,2) or not np.all(np.isfinite(cov)):
        raise ValueError("Expected finite 2x2 mean covariance")
    if not np.allclose(cov,cov.T,atol=1e-10,rtol=0) or np.linalg.eigvalsh(cov).min() < -1e-10:
        raise ValueError("Invalid joint covariance")
    if price < 0 or kappa < 0:
        raise ValueError("Nonnegative price and risk coefficient required")
    v=np.array([1.,-price]);var=max(0.,float(v@cov@v))
    mean=mean_payoff-price*mean_future_calls
    return {"mean":mean,"mean_variance":var,"lower":mean-kappa*sqrt(var),
            "positive_probability_lower_cantelli":None if mean<=0 else mean*mean/(var+mean*mean),
            "scope":"supplied posterior of conditional means"}


def robust_retention(common_law_context_gains):
    """Finite common-law minimax LP. Columns ALREADY contain context mass.

    Vertices must be complete joint laws, never independently combined rows.
    Empirical/bootstrap vertices are a working uncertainty set unless coverage
    is independently supplied. Returned probabilities may require randomization.
    """
    from scipy.optimize import linprog
    A=np.asarray(common_law_context_gains,dtype=float)
    if A.ndim != 2 or not all(A.shape) or not np.all(np.isfinite(A)):
        raise ValueError("Finite nonempty L by m matrix required")
    L,m=A.shape
    obj=np.r_[np.zeros(m),-1.]
    result=linprog(obj,A_ub=np.c_[-A,np.ones(L)],b_ub=np.zeros(L),
                   bounds=[(0,1)]*m+[(None,None)],method="highs")
    if not result.success:
        raise RuntimeError(result.message)
    p=result.x[:m]
    alpha=-result.ineqlin.marginals
    primal=float(np.min(A@p))
    dual=float(np.maximum(alpha@A,0).sum())
    return {"retention_probability":p.tolist(),"primal":primal,"dual":dual,
            "law_mixture_dual":alpha.tolist(),"duality_gap":dual-primal,
            "scope":"declared finite joint-law set; fixed reached population"}


def entropic_certainty_equivalent(probabilities, net_values, beta):
    """Finite-law Gibbs risk score; beta has units inverse payoff.

    This is a changed risk preference, not an additional information reward.
    Zero-mass outcomes are excluded from the tilted law's support.
    """
    p=np.asarray(probabilities,dtype=float);z=np.asarray(net_values,dtype=float)
    if p.ndim!=1 or p.shape!=z.shape or len(p)==0 or beta<0:
        raise ValueError("Invalid finite law/beta")
    if not np.all(np.isfinite(p)) or not np.all(np.isfinite(z)) or not isfinite(beta):
        raise ValueError("Nonfinite input")
    if np.any(p<0) or abs(p.sum()-1)>1e-12:
        raise ValueError("Probability law must be normalized")
    p=p/p.sum()
    if beta==0:
        return {"certainty_equivalent":float(p@z),"tilted_probability":p.tolist()}
    active=p>0
    low=float(z[active].min())
    weight=np.zeros_like(p)
    weight[active]=p[active]*np.exp(-beta*(z[active]-low))
    total=float(weight.sum())
    if beta*float(z[active].max()-low) < .5:
        delta=fsum(float(x) for x in p[active]*np.expm1(-beta*(z[active]-low)))
        ce=low-log1p(delta)/beta
    else:
        ce=low-log(total)/beta
    return {"certainty_equivalent":ce,
            "tilted_probability":(weight/total).tolist()}
