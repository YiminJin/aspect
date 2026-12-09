# Signed RSF on the straight cohesive curve

Stationary signed RSF passed. Translating signed RSF failed the local stress and knot-force gates on both rank layouts. Replacing the transported incoming fields with the analytic midpoint histories at the same receivers reduced the maximum rigid-stage stress error from 680.831 Pa to 0.02948 Pa. This localizes the physical failure to incoming spatial history accuracy during translation on the fixed Cartesian mesh.

The experimental cleanup base is 881a59273e6e0937478718123134f184f114d261. The reference and gates were committed in dd57397bd. The implementation is 38b402ed44f1aac3aa07b813c51c6b0b89891544. All physical cases used a 64 × 32 mesh, a 10 ms step, six Gauss points per cell direction, frozen damage production, finite bulk viscosity and four free speeds. Each MPI rank used one thread. The prescribed compression provider returned 3000 Pa at all 96 material stations.

| Fixture | Ranks | Corrections / retries | FGMRES iterations | Ledger work (J/m) | Rigid midpoint / recovered peak stress error (Pa) |
|---|---:|---|---:|---:|---|
| Stationary plus | 1 | 1 / 0 | 2100 | 0.361818915980 | 0.04522 / 0.06974 |
| Stationary plus | 2 | 1 / 0 | 1400 | 0.361818915980 | 0.04522 / 0.06974 |
| Stationary mirror | 1 | 1 / 0 | 2100 | 0.361818915980 | 0.04522 / 0.06974 |
| Stationary plus, forced repeat | 1 | 2 / 1 | 4200 | 0.361818915980 | 0.04522 / 0.06974 |
| Translating plus | 1 | 1 / 0 | 1400 | 0.360443366723 | 680.83127 / 752.69162 |
| Translating plus | 2 | 1 / 0 | 1400 | 0.360443366723 | 680.83127 / 752.69162 |

## Stationary load

| Material node | Actual plus speed (m/s) | Actual projected resistance (Pa) |
|---:|---:|---:|
| 0 | −0.0454895803 | −1236.120754 |
| 1 | +0.0929089469 | +2300.567372 |
| 2 | −0.0350215194 | −1104.056719 |
| 3 | −0.0220712263 | −1094.356903 |

The largest speed and traction discrepancies were 0.0122% and 0.0148%, within 0.5%. The maximum normalized kinematic and resistance rows across the stationary runs were 1.03e−15 and 3.17e−16, against 1e−9. Mirroring reversed the signed fields. The positive and negative intervals contributed 0.231662473 and 0.130152960 J/m on the plus load and exchanged values on the mirror. The refined independent law integral at the measured plus speeds gave 0.361815433091 J/m, including 0.040224112075 J/m of radiation damping. The native work, projected work, fixed-rule law integral and ledger agreed within 1e−15 J/m. The continuum reference at the analytic speeds is 0.361798777913 J/m.

All station ages passed the independent half- and full-step checks. Accepted age ranged from 0.0730621710 to 0.1877722131 s on the plus load. The repeat reproduced the accepted age, node and balance files byte for byte. A separate 16 × 8 continuation from the first accepted checkpoint reproduced the second accepted vertex, station age, native tensor, FE and work files byte for byte. The optional timestepper reads the same accepted material station ages and interpolates both the parent and completed rates at those station identities. With the optional controller active on the 16 × 8 stationary case, 11 accepted intervals and six retries reached 0.02 s. Every parent matched the preceding accepted age. The maximum independent stage or endpoint age error was 2.78e−17 s.

| Relative perturbation | Production curve action error, plus, 1 rank | Condensed momentum action error |
|---:|---:|---:|
| 1e−2 | 1.8465e−5 | 2.83e−12 |
| 1e−3 | 1.8471e−7 | 5.85e−14 |
| 1e−4 | 1.845e−9 | 5.42e−13 |
| 1e−5 | 3.00e−11 | 5.64e−12 |
| 1e−6 | 4.63e−10 | 5.15e−11 |

Freezing the age derivative changed the independent continuum action by 2.647819%. Substituting incoming age changed a force coefficient by 24.50625 Pa. Vertex collocation gave 0.282732033 J/m. Refining the zero-split continuum integral met the 1e−5 Pa and 1e−9 J/m budgets. At the analytic speeds the fixed station rule differed by at most 0.114295 Pa and 3.48131e−6 J/m. The unit suite passed 3,561 assertions in 88 cases, including small signed speeds, analytic zero slope and full aging at the two interior slip zeros.

![Signed nodal speed, actual projected resistance and material station age](signed-traction-age.png)

The stationary plus run is plotted against material arclength. The dots in the second panel are the signed station law. The solid line is the returned Q1 projection. The bottom panel shows each station's incoming, midpoint and accepted age in seconds.

## Translating load

Both layouts reproduced the 0.03 m and 0.06 m shifts, signs, discrete rows, station aging, tangent and work identities. The refined law integral was 0.360439911021 J/m. Peak stresses failed while support RMS stayed within 200 Pa (63.39 Pa at rigid midpoint and 71.59 Pa at recovery). The separately measured knot slip and Maxwell forces were −17.653733 and +17.664852 Pa m against −17.036185 and +17.036185 Pa m. Both deviations exceed 0.340724 Pa m. Their sum, +0.011119 Pa m, passes. The moving MPI comparison also flagged five published zz and 29 xy samples at the original component tolerances. Maximum differences in those columns were 1.14e−8 and 2.60e−8 Pa, respectively.

At first failure in spatial (x,y) order, cell 472_0:, native point 5 is at (0.876055164, 0.342694836) m. The incoming phase was 0.0017714713 against 0.0035597946, resolved parent stress was 4236.08998 against 4280.02231 Pa and engineering recoverable strain was −0.0008241053 against −0.0015009427. Resolved rigid-midpoint stress was 3177.15806 Pa against 2500 Pa. Substituting all three exact histories together on the actual rule gave 2499.99372 Pa there. Across the mesh the same substitution gave 0.02948 Pa peak stress error, knot forces −17.036217 and +17.036185 Pa m, and native and line work of 0.361788663869 J/m. The dashpot control on the signed-RSF build reproduced its archived moving CSVs exactly and failed at the same first material receiver. Spatial accuracy of the moving incoming histories remains open for review.

## Reproduction

Build ASPECT Release and the benchmark plugin with matching headers. Run from the worktree root with NumPy, SciPy and Matplotlib available. Use the checkout's MPI launcher on PATH.

~~~sh
b=$PWD/build-maxwell-curve/release
out=$(mktemp -d /tmp/signed-rsf-replay.XXXXXXXX)
r=$PWD/refactoring/phase-field-fault/results/signed-rsf-45
export ASPECT_SOURCE_DIR=$PWD DEAL_II_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH=/opt/openmpi/5.0.6/bin:$PATH
export LD_LIBRARY_PATH=/opt/openmpi/5.0.6/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export OMPI_MCA_accelerator=null
cmake --build "$b" --target aspect -j3
cmake -S benchmarks/growing_fault/nodal_friction -B "$out/plugin" -DAspect_DIR="$b" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/gcc/12.4.0/bin/g++
cmake --build "$out/plugin" -j2
python3 -Bu "$r/replay.py" "$b/aspect-release" "$out/plugin/libnodal_pilot.release.so" "$out/cases" "$out/results"
python3 "$r/plot.py" "$out/cases/plus" "$out/results/signed-traction-age.png"
~~~

The replay exits with a failure status after measuring both translating layouts, writing the receiver substitutions and comparing the two rank layouts. See the case-specific metrics, station, node, stress, work, tangent and MPI CSVs for the individual gates. Raw cases from this run are in /tmp/pre-c-removal/c1. The final binary reproduced all 11 serial stationary and 17 two-rank moving CSV files in /tmp/pre-c-removal/confirmed.
