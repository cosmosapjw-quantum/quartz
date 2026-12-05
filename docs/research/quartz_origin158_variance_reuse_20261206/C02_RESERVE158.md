# N158-C02 — Quantized snapshot with its own population mean

Date: 2026-12-06, Asia/Seoul. Status: derived; exact finite prototype checked.
Reserve consumer, separate from the eight frozen production arms.

## Equation, stored data and consumer

Condition on a fixed pre-draw parameter and actual positive proposal q. Let
`s_i` be any finite stored control vector, including a quantized approximation
to the snapshot gradient. Store its own exact weighted mean
`mu_store=sum_i w_i*s_i`. Then

`g_hat=mu_store+(w_I/q_I)*(g_i(theta)-s_I)`

has conditional mean `sum_i w_i*g_i(theta)`. The proof is direct expectation
with the actual categorical law. A minibatch of independent draws averages
these terms. If the program instead pairs this compressed residual with the
original uncompressed mean `mu_snapshot`, its conditional bias is exactly
`mu_snapshot-mu_store`. This is the executable failure the construction removes.

For a fixed head, store quantized probabilities Q_i and form
`s_i=(nu_i*Q_i-y_i)h_i^T`. The selected residual is
`nu_i*(p_i(theta)-Q_i)h_i^T`, and the corresponding population mean must be
formed from those same Q_i bytes. Q_i is a control vector; it need not be an
exactly normalized probability vector for this expectation identity. Target,
mask, feature and true mass identities remain fixed.

If `e_i=g_i(theta_snapshot)-s_i`, the residual is
`[g_i(theta)-g_i(theta_snapshot)]+e_i`. Its one-draw variance obeys the conservative
composition

`sqrt(V_compressed) <= sqrt(V_exact_CV) + sqrt(sum_i w_i^2*||e_i||^2/q_i)`.

This follows by the triangle inequality for centered random variables and
variance no larger than second moment. It explicitly retains compression error.
In particular a compressed cache generally has **nonzero variance at refresh**.
The already paid true full mean can still supply a separately identified exact
first update; subsequent compressed-cache updates use their own stored mean.

## Exact witness and limits

For equal weights/proposal, take true snapshot gradients `(1/3,2/3)`, stored
controls `(1/4,1/2)` and current gradients `(1/2,3/4)`. The correct estimator's
mean is `5/8`. Pairing its residual with the wrong snapshot mean introduces
bias `1/8`. At the refresh parameter, the correctly compensated compressed
estimator has variance `1/576`, so silently treating it as R03's zero-innovation
fusion would be false. `check_C02_C10.py` verifies these equalities exactly.

Quantization storage, its population-mean construction, decoding and extra
variance are paid consumer costs. Lower precision is not itself evidence of
faster equal-quality training. The real-law proof does not certify rounded
mean reductions. C03 supplies a bounded precision-allocation prototype.

Direct157 parents: N157-C02, N157-C08. Historical component: N153-R06. Novelty
is the matched compressed-control mean and its explicit refresh/error ledger,
not the general control-variate identity. Original P2 remains unchanged.
