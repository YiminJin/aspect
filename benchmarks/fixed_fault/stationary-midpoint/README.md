# Stationary fault at 0, 12.5 and 25 ms

These SI samples come from the independent NumPy solve in
`stationary_reference.py` for `stationary.prm` at bd47dfdaf. The older
`stationary-reference` records exponential Maxwell initialization.
Regenerate into an empty destination from the source root, optionally
passing one or more ASPECT output directories for equation checks.

```sh
cd benchmarks/fixed_fault
python3 stationary_reference.py /tmp/new-stationary /path/to/output-stationary_fault
python3 compare_snapshots.py stationary-midpoint /tmp/new-stationary
```

Initialization uses 0.1 s for midpoint Maxwell mechanics only. Each
positive step transports and rotates the accepted tensor for half a
step, solves Q2/Q1 mechanics with Q1 rates and half-step vertex ages,
recovers endpoint stress and applies the second rotation and transport.
Both halves use accepted velocity and spin. Age and slip advance once.
The regression compares time, duration, three material labels and all
36 cell and quadrature samples with the original comparison budgets.
