# Additional algebra for the energy lift

All statements use independent, state-independent masks across rounds. The same availability mask is reused in prediction and correction unless separate stage masks are explicitly introduced. Predictor/corrector constants are common across players. These notes explain calculations in the main paper and do not extend their scope.

## Scalar calculation and the role of stage coupling

For K = [[0,1],[-1,0]], reuse of M = diag(u,v) gives

~~~text
A = [[1-abuv, -bu],
     [bv, 1-abuv]].
~~~

Its Gram off-diagonal is b(1-abuv)(v-u). Equal bit marginals make the two singleton probabilities equal, so this vanishes in expectation. Each diagonal is 1+pb²−2qab+qa²b². Completing the square gives 1−q+q(ab−1)²+pb². This is a conditional identity for predictable rates only because the future masks are independent of those rates and the past.

With P = diag(u,v) and C = diag(s,t), the map is

~~~text
A = [[1-absv, -bs],
     [bt, 1-abtu]].
~~~

Its Gram off-diagonal is b(t-s)+ab²(sv-tu). Equal marginals and symmetric coverage h = E[sv] = E[tu] make the expectation zero. The scalar formula therefore depends on h, not merely within-stage co-activation. Opponent-swapped stages and cyclic singleton sampling change h; they are outside the lower bound for an unchanged same-round mask.

At fixed predictor a, the corrector minimizer is b = qa/(p+qa²). Its factor is 1−q²a²/(p+qa²). The limit 1−q as a tends to infinity is not attained at finite positive constants. The balanced finite pair is not a global optimizer.

## Why the four-player energy closure is exact

Set J = [[0,1],[-1,0]] and K = I₂ ⊗ J + γ J ⊗ I₂. Put

~~~text
w1 = z1 + i z2,  w2 = z3 + i z4,
xi+ = (w1 - i w2)/sqrt(2),
xi- = (w1 + i w2)/sqrt(2),
nu+ = gamma - 1,  nu- = -(gamma + 1).
~~~

The modes are orthonormal, with e+ + e- = ||z||². K multiplies mode j by i nu_j. In this basis the availability matrix has diagonal m = (U+V)/2 and off-diagonal d = (U−V)/2.

Idle and full masks are diagonal. Singleton masks have m = 1/2 and d = ±1/2. Their sampled-map diagonal entries are

~~~text
1 + ab nu_j/2 - i b nu_j/2.
~~~

The off-diagonal entry in row j, column k is

~~~text
-i b d nu_k + 2ab m d nu_k.
~~~

The two singleton events have the same probability p−q. Their diagonal entries agree while off-diagonal signs reverse. Consequently every cross-mode term in each squared modulus cancels conditionally, for every deterministic profile. No assumption about phases, circular complex distributions, or isotropic random initialization is used.

Taking squared magnitudes gives the nonnegative energy operator:

~~~text
B_jj = 1 + 2ab[(p-q)nu_j - q nu_j²]
         + b²(p+q)nu_j²/2
         + a²b²[(p-q)nu_j²/2 + q nu_j⁴],
B_jk = (p-q)nu_k² b²(1+a²)/2, j != k.
~~~

Its entries are expectations of squared sampled-map entries. The signed polynomial representation of B_jj does not invalidate nonnegativity. The exact recurrence is E e_t = B^t e_0, with B^t denoting a matrix power. Each nonnegative initial energy vector can be realized by a real action profile, so spectral radius below one is equivalent to stability for every profile.

## Unequal common rates

For γ > 1, the plus-mode term linear in ab is 2ab(γ−1)(p−γq). At q/p ≤ 1/γ it is nonnegative, and the b² terms are positive. Thus B_++ > 1. Both modal transfers are positive since q < p. Any nonzero initial energy either already occupies the plus mode or reaches it after one round, proving geometric expected-energy growth at fixed positive rates.

Above the threshold fix any finite a > 0. Write B = I + bD + b²T. D is diagonal with

~~~text
D_++ = 2a(gamma-1)(p-gamma*q) < 0,
D_-- = -2a(gamma+1)(p+gamma*q) < 0.
~~~

T is nonnegative. Choose b below the minimum of −D_jj/(sum_k T_jk). The nonnegative B has both row sums below one, so its radius is below one. This is an explicit stable construction, not just a numerical search.

## Equal-rate threshold

Substituting a = b = η gives B = I + η²L + η⁴Q, with Q nonnegative and positive on the diagonal. For γ > 1,

~~~text
tr(L) = p(gamma²-3) - q(3gamma²-1),
det(L) = (1-gamma²)[2p² + (gamma²-1)pq - 2gamma²q²].
~~~

The positive root of 2+(γ²−1)r−2γ²r² is

~~~text
r_c = [gamma²-1 + sqrt((gamma²-1)² + 16gamma²)]/(4gamma²).
~~~

It lies strictly between 1/2 and 1. Above it, L has positive determinant and negative trace. Below or at it, its largest real eigenvalue is nonnegative. When q < p, L is irreducible Metzler and has a positive eigenvector for this eigenvalue. The quartic term proves strict instability at the equality boundary. At q = p the modes decouple and sufficiently small equal steps are stable.

The check script tests the sign of L+η²Q's leading eigenvalue near the boundary, since the corresponding multiplier 1+η²lambda can round to one at machine precision.

## Keep the two witnesses distinct

At p=1/4, q=3/20, γ=2, η=1/5:

~~~text
B = [[6277,117],[13,6001]]/6250,
spr(B) = (6139 + 3 sqrt(2285))/6250 > 1.
~~~

Every isolated edge contracts, and the mean operator contracts, but the second moment grows. Unequal constants a=1, b=1/20 repair this witness.

At the same p,q and γ=3/2, q/p=3/5 < 2/3. No positive common constant rate pair stabilizes the network, although isolated edges contract at equal steps below 2/(3 sqrt(3)). Its mean operator is also unstable: the plus-mode real correction is +ab/80. This second example does not establish mean-stable/mean-square-unstable behavior.

Both statements exclude per-player rates, preconditioners, changed stage schedules, state-dependent masks, and alternative learners. The singular γ=1 case needs equilibrium-set distance. Growing second moments do not establish almost-sure divergence, and a bounded projected model cannot have unbounded mean-square error.
