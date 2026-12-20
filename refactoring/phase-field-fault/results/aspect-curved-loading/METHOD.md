# What the trial controls and what the evidence tests

## Fixed mechanics

The equations, quadratures, Newton solve and physical units are those
of the 20C.6 METHOD and its referenced 20C.4 and 20C.5 derivations.
On the same 36 × 24 Cartesian plane the experiment imposes
$S(t)=82\,\mathrm{MPa}\, t/(8\,\mu\mathrm{s})$ by the wall lift.
The prescribed rising trace is fixed. Q2 motion, pinned Q1 pressure and
the irreversible DG2 Bernstein phase solve mixed equilibrium with the
same AT1 energy. In the normal-section notation of that method,
$U=I(A)=D-Cf$ and $f$ is the signed asinh resistance including
radiation. Length, slip, time, velocity and traction use m, m, s, m/s
and Pa. Calculations use SI even where plots display µs, ns or ps.

For $y=(U,\theta,\ell)$ and $k=(V,1-|V|\theta/D_c,|V|)$, write
$\gamma=2-\sqrt{2}$, $\alpha=\gamma/2$, $\beta=1/[2(2-\gamma)]$.
The two stage times are $t_n+\gamma h$ and $t_n+h$. Each stage solves
the coupled system including its own implicit age. The updates are

$$y_g=y_n+\alpha h(k_n+k_g),\qquad
y_e=y_n+h[\beta(k_n+k_g)+\alpha k_e].$$

Use $d_n\le d_g\le d_e<1$ and the original normalized reaction
$R_i=r_i/m_i$, nonnegative on the obstacle and zero on moving rows,
with $2.4\,10^{-13}$ normalized tolerance. The full check includes
blocked rows. A motion bit is the strict positive difference of
successive extended-precision coefficients. Only the endpoint
advances the accepted history, including station age, signed slip,
travel and the pointwise variation of $A$. The accepted ledger sums
endpoint work. A stage or probe adds its own partial work to the
ledger of its accepted parent, in J/m. Raw external work less change
in storage, friction and radiation closes with the original signed
numerical and obstacle terms. Loading comparisons of work reset this
ledger at each original knot. Each physical path remains continuous.

## New experiment

`Loading.adapt` calls `Integrator.solve` for the ordinary coupled
proposal. It calls `Loading.check` for step doubling and `publish` for
one accepted pair. The old solver initializes Newton with the previous
stage and keeps no physical history between trials. The two halves
begin with the original parent and the left endpoint respectively.
Each of the seven fields at every established section is observed in
binary64. Rate scores are computed from those observations. The
normalized absolute and mixed indicators are independent of KKT
usage. The 822 Pa ceiling checks traction independently. No new key is
admissible before the handoff. Thereafter the 196 newborns keep their
absolute rate criterion on every comparison.

A full trial failing the 0.25 safety test is removed together with
the right half, whose parent will change. The left half is available
as a whole-step trial for recursive checking. The right half must be
rebuilt. A delayed quiet predecessor is held in memory. At a later
movement warning its own parent remains available for correction,
after which the stale successor is discarded. With a passing
lookback the original predecessor and successor are still compatible.
Window-only shadow checks never change acceptance. All comparisons
are internal to this decision tree. No archived events, row numbers,
reference estimates or output times identify a step to refine.

The independent observer reconstructs mixed equilibrium, the pressure
gauge, the original phase inequality and gate, capacity, section
projection, implicit return, history updates in both TR-BDF2 forms,
power, walls and support. `certified` rechecks both receipts of every
loading trial, even when the trial was discarded. The tree audit
recomputes per-key ratios, verifies the identity and times of each
pair of half steps, and checks the retained predecessor chain.
The screen cost excludes the two extra solves per shadow check only
in a separately labelled estimate. Both the true instrumented cost and
the lookback cost are retained. A retry below a ratio of one measures
the extra margin spent on safety. A comparison of the whole trial and
the carried answer measures its actual effect. Neither proves what the
exact solution would have been.

## Independent tests

The aligned and shifted grids follow the prospectively fixed rules.
The third grid repeats the aligned calculation more finely on the
five intervals alone. Each uses its own full-step motion bits, with
recursive bisection on a change and no access to the estimated error.
Thus each can also miss substage events. Their differences are finite
resolution measurements. `matched_loading.probes` uses an identical
binary64 endpoint if present. Otherwise it solves anew from the last
distinct earlier reference endpoint to the requested time, including
at the candidate's g. An endpoint separated by four clock ulps or less
is re-solved from one parent earlier to avoid a degenerate internal
clock. The probe never becomes the reference parent.

`local_defects.repeat` restores the exact candidate parent of every
terminal check with a motion change on the whole or either half, plus
the largest quiet score per knot. It resolves that proposal in four
and in sixteen pieces shifted by 0.31 of the interval spacing. It also
solves to the accepted internal clocks. At the worst section of each
trajectory comparison it records the signed identity

$$V_\mathrm{path}-V_\mathrm{ref}
=(V_\mathrm{path}-V_\mathrm{local})+(V_\mathrm{local}-V_\mathrm{ref}).$$

The first term estimates the local error of the retained answer.
The second includes inherited history **and** remaining integration
error in both comparison paths. The two local placements test this
interpretation. An endpoint comparison can hide an internal excursion.

## After 5.71875 µs

The earlier `Run.event` repeats restricted low and high solves and
checks their ties before assigning permission. Origins and the
one-second right-limit ages are independent on every history.
`Buffered` uses the unchanged bounded four-piece rule at nominal 64
and 32. `PathRun` integrates the independent 512 placements through
their own searches with the local 0.25 ps ceiling. The old depth-four
pilot defines the buffer for the **references**. The candidate never
uses their switches.

The original two-way substitution test holds the mechanical fields
fixed, substitutes the other computed resistance and checks reaction
changes. The coupled stage test checks actual motion, admissible held
reactions and the relative margin at matching samples. Their original
absolute rate test remains in force. The separate interval test checks
positive growth between the same two times even if one increment spans
a switch. The linked calculation carries the whole FE state through
both tips' observation clocks on one path per reference. It includes
release, stop and subsequent holds. Reaction agreement requires
$|\Delta R|/\min(R_1,R_2)<1/2$ on fully held spans. The first wholly
held reaction, two subsequent complete steps and the final holds are
retained separately. The earlier four-ulp canonicalization of equal
physical clocks is preserved on activation. The cross-history suffix
test observes both tips on exact common stage clocks. All paths stop
at 5.75 µs.

Only the independent experiment changes. There is no new Simulator
path, production class, public header or acceptance policy.
