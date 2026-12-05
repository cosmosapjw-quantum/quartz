# N158-C01 — Support-preserving finite-grid importance sampling

Date: 2026-12-06, Asia/Seoul. Status: derived and exact finite prototype checked;
the root owns production Rust implementation. This is a new concrete consumer
of R03/R04, not a new importance-sampling theorem or a discrete optimum claim.

## Digital law and construction

Choose an integer grid size `S` and a support floor `epsilon>0`. Set
`f=ceil(S*epsilon/n)` and require `n*f<=S`. Given any finite nonnegative proposal q with sum one,
construct nonnegative integer counts `k_i>=f` whose sum is exactly S. Start
with `max(f,floor(S*q_i))`, then deterministically repair the total by adding
counts or subtracting only from coordinates above f. Feasibility of the floor
guarantees that downward repair has sufficient slack. Record the actual count
vector, tie rule and any departure from the real optimizer.

For a uniform integer `J` in `{0,...,S-1}`, select the unique half-open CDF cell
containing J. Exactly `k_i` integers select i. Hence the actual probability is

`q_digital,i = k_i/S >= epsilon/n`,

and the exact conditional expectation identity is

`E[w_I*g_I/q_digital,I] = sum_i w_i*g_i`.

The same identity applies to R03's selected current innovations. Dividing by
the original continuous q instead generally gives a nonzero bias. When ideal
q is normalized **and already obeys q_i>=epsilon/n**, the stated monotone
count repair has
`||q_digital-q||_1 < 2*n/S`: each initial count differs from `S*q_i` by less
than one; the total repair is no larger than the sum of those initial errors.
The floor premise is needed for that error bound: at S=128, n=2, epsilon=1/5
and q=(1,0), feasible repair gives (115,13), whose L1 change is 13/64, larger
than 2*n/S=1/32. Construction and exact digital-law expectation still hold;
only that small-perturbation bound fails. No optimality over integer count
vectors is asserted. The measured envelope
objective can be compared directly with R04's real optimum.

The production contract uses `S=2^53` and exact rational `epsilon=1/5`, so the
floor is `(S+5*n-1)//(5*n)`. The current small populations satisfy feasibility.
A deterministic SplitMix64 stream supplies reproducible grid indices; the
conditional expectation theorem refers to the declared ideal uniform-draw
law. Seeded deterministic execution is not a proof of iid randomness.

## Discriminating exact witness

At `S=16`, `q=(2/5,2/5,1/5)` and equal objective weights, deterministic largest
fraction addition produces `k=(7,6,3)`. With gradients `(1,-2,4)`, the full mean
is 1. Enumerating all 16 integers gives exactly 1 with the digital denominator,
but `95/96` with the nominal denominator. The missing `1/96` is an explicit
finite-grid bias, not an observed performance difference.

`check_C01.py` additionally checks support, exact total mass, expectation and
the quantization bound on finite rational examples, including the infeasible
floor boundary. `C01_CHECK.json` binds its actual result to the source hash.
Integer overflow, the precise PRNG-to-grid conversion and the actual Rust CDF
search are following implementation obligations.

Direct157 parents: N157-C08 and N157-R02. Current-cycle dependencies: R03 and
R04. The mission link is to make the proposed exact correction match the
actual executable sampling law while retaining the exploration floor and
complete paid-proposal cost.
