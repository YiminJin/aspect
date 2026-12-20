# Additional resolution check

At identical binary64 endpoints in interval 85 the every-step run
differed by up to 2.517 mixed allowances from the aligned 128 control,
against 33.45 for the screen and 92.50 for the unchanged mesh in time.
The 128 grid can be coarser than an accepted adaptive step there. This
comparison alone cannot identify which solution is more accurate.

Before inspecting the shifted solution or interior probes in that
interval, add a third integration at four times the aligned density
through **only** intervals 82–86. Restart at the same 4.875 µs parent
as the aligned control. Preserve its movement bisection rule. Test all
candidate clocks against it and measure how the reference discrepancies
change at the very same clocks. This resolves the short window further
without any global 512 ramp or imposed switching times. Keep the
original scores and decisions, including failures against the first
reference. Do not change the candidates.
