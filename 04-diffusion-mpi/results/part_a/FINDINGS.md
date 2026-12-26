# Part A findings (local machine) and notes for the report

Machine: laptop `device`, AMD Ryzen 7 4800H (Zen 2, 8 cores / 16 threads, AVX2 + FMA,
8 MiB L3), Ubuntu 24.04, g++ 13.3.0, Open MPI 4.1.6. Everything here is produced by
`./run_part_a.sh` and `plot_equilibration.py`; the raw outputs are in this directory.
Reference build: `mpicxx -O3 -march=native -std=c++17 diffusion.cpp`.

## Q1 Implementation

- Strip decomposition: rank r owns n_r = floor(N/P) + (1 if r < N mod P) whole lines,
  starting at global line r*floor(N/P) + min(r, N mod P). Local array (n_r+2) x N with
  ghost lines 0 and n_r+1. Two arrays, pointers swapped after each step.
- Halo exchange: two `MPI_Sendrecv` calls per step with distinct tags (`kTagToUp`,
  `kTagToDown`), so P=2 (both neighbours are the same rank) and P=1 (self) work.
- Validation: N >= 8, P <= N, 0 < D <= 1/4, steps >= 0, init in {mode, squares}; rank 0
  prints the reason and `MPI_Abort(MPI_COMM_WORLD, 1)` stops every process
  (`validation_errors.txt`: nine rejected command lines, exit code 1 each).
- Timing as in the slides: `MPI_Barrier`, `MPI_Wtime` around the step loop on every rank,
  `MPI_Reduce(MPI_MAX)`; t_comm accumulated around the halo exchange, reduced with MAX and SUM.

## Q2 Exact test (mode, N=100, D=0.1, 5000 steps)  -> `exact_test.csv`

| P | lines per rank | max |u - exact| |
|---|---|---|
| 1 | 100 | 7.938e-15 |
| 2 | 50+50 | 7.938e-15 |
| 3 | 34+33+33 | 7.938e-15 |
| 4 | 25+25+25+25 | 7.938e-15 |

Identical error for every P (the fields are bitwise identical, see Q3), of order 1e-14 as
expected: after 5000 steps g^t = 0.139, so the mode amplitude is still 0.035 and the test is
sensitive. P=3 exercises the uneven strips.

## Q3 Bitwise reproducibility (squares, N=250, D=0.1, 10^4 steps)  -> `reproducibility.csv`, `cmp_output.txt`

All five gathered fields (`MPI_Gatherv`, 62 500 doubles) are byte-identical: `cmp` exits 0 for
P=2,3,4,7 against P=1 and all SHA-256 sums are `9a44c002254dcd6a...`.

| P | lines per rank | sum u (17 significant digits) |
|---|---|---|
| 1 | 250 | 5766.0000000000637 |
| 2 | 125+125 | 5766.0000000000155 |
| 3 | 84+83+83 | 5766.0000000000073 |
| 4 | 63+63+62+62 | 5765.9999999999754 |
| 7 | 36x5+35+35 | 5765.9999999999845 |

Exact value 5766 = 3844*1 + 3844*0.5 (62 x 62 cells per square for N=250).

**Why the sums differ although the fields are identical.** Floating-point addition is not
associative. Each rank adds its own cells in row order and `MPI_Allreduce` then combines the
P partial sums in an order that depends on P (and on the reduction algorithm). Different
groupings round differently; the spread (about 9e-12 on a sum of 5766, i.e. 1.5e-15 relative,
~7 ulp) is the accumulated rounding of ~62 500 additions, not a difference in the data.

**Why global indices are essential.** The initial condition must be a property of the problem,
not of the decomposition. If each rank placed the squares by its local line index, the
initial state (and therefore the whole solution) would change with P, the gathered fields
could never agree, and the exact test would only pass for P=1. With global indices every rank
fills exactly the cells it would own in the serial run, and the halo exchange copies values
exactly, so the result is independent of P to the last bit.

**-O0 versus -O3 -march=native (P=1).**  -> `opt_flags_diff.txt`, `opt_flags_matrix.csv`

| build | identical to -O3 -march=native | identical to -O0 | max |diff| vs -O0 |
|---|---|---|---|
| -O3 -march=native | yes | no (5234 of 62 500 cells differ) | 8.33e-17 |
| -O0 | no | yes | 0 |
| -O3 -march=native -ffp-contract=off | no | **yes** | 0 |
| -O3 (no -march=native) | no | **yes** | 0 |

The largest difference is 8.3e-17 at a cell with |u| = 0.26, i.e. about one ulp (3.2e-16
relative); the 17-digit sums agree. The cause is proven, not guessed: switching off FMA
contraction (`-ffp-contract=off`) or dropping `-march=native` (no FMA instructions on baseline
x86-64) restores bitwise identity with -O0. With `-march=native` GCC fuses `c + D*(...)` into
one fused multiply-add with a single rounding; the unfused code rounds twice.

What it means: bitwise agreement is only expected between builds with the same instruction
selection (same compiler, flags and CPU family). Across machines or compilers, results can
only be compared with a tolerance of a few ulps per operation, grown over the time steps;
here 10^4 steps changed at most one ulp because the scheme is contractive (every step
averages). The Irgetas builds (Zen 4, GCC 14.3, AVX-512 + FMA) will differ from the laptop
fields at this 1e-16 level but must still agree among themselves for all P.

## Q4 Conservation and equilibration (squares, D=0.1, check every 20 steps, tol 1e-4)  -> `equilibration.csv`, `equilibration/`

| N | t_eq | t_eq / N^2 | max rel. drift of M | eps at t_eq |
|---|---|---|---|---|
| 32 | 1 840 | 1.7969 | 1.2e-15 | 9.42e-05 |
| 64 | 7 300 | 1.7822 | 3.0e-15 | 9.94e-05 |
| 128 | 29 180 | 1.7810 | 5.5e-15 | 9.98e-05 |
| 256 | 116 680 | 1.7804 | 1.2e-14 | 1.00e-04 |

Runs used P=4; a P=1 rerun of N=128 gives the same t_eq and an identical eps(t) column
(`equilibration/p1_vs_p4_check.txt`). All runs converged far below the safety limit 10 N^2.
M(t) is conserved to round-off: the drift grows roughly like sqrt(#steps) x 1e-16.

**Slope of ln eps at late times (N=128)**: ln g = -2.40938e-4. Fitted slope over eps < 1e-3:
-2.4297e-4 (0.84 % steeper); over the last 10 % of the run: 0.34 % steeper; over the last
five intervals: 0.24 % steeper (`equilibration/decay_fit.csv`). The excess shrinks in
proportion to eps because the next slowest modes, (k_i,k_j) = (±1,±1), decay as g^{2t}: their
share of eps is r ≈ 2.7 g^t ≈ 24 eps, and the local slope is ln g (1 + r/(1+r)); at
eps = 1e-4 this predicts 0.24 %, as measured. The curve therefore approaches the exact rate
ln g from below and the agreement is quantitative.

**Why t_eq ∝ N^2.** The slowest Fourier modes decay by the factor g = 1 - 4D sin^2(pi/N) per step,
so ln g ≈ -4 D pi^2 / N^2 for large N. Reducing eps from the amplitude A of these modes to the
tolerance takes t_eq ≈ ln(A/tol) / |ln g| ≈ N^2 ln(A/tol) / (4 D pi^2) steps. For the squares
pattern the (±1,0),(0,±1) amplitude is A = 4|û(1,0)| = sqrt(2)/(4 pi) ≈ 0.1125, so
t_eq / N^2 ≈ ln(1125)/(0.4 pi^2) = 7.03/3.95 = 1.78, exactly the measured ratio (predicted
t_eq = 116 629 for N=256 vs 116 680 measured). Physically: diffusion moves a quantity a
distance ~ sqrt(kappa t), so covering a system of linear size L takes t ~ L^2/kappa. Doubling N
at fixed D (fixed kappa tau/h^2) doubles the size in cell units and quadruples the number of steps.
Plot: `figures/a4_equilibration.pdf` (panel a: N=128 with fit and ln g; panel b: all N collapse
against t/N^2).

## Local extras (not for the cluster tables)

- Local ping-pong smoke test, both ranks on the laptop (`../pingpong-local/`): alpha = 0.12 µs,
  beta = 6.0 GB/s with the relative-residual fit; T(8 B) = 0.136 µs, peak 7.5 GB/s at 2 KB, a dip
  at 8 KB (eager-to-rendezvous switch of the shared-memory transport). The slides quote
  0.1-0.5 µs and 10-20 GB/s within a server node.
- P=1 step time on the laptop: 1.35 ms (N=1024, 16 MB working set, L3-resident on a server),
  21 ms (N=4096, 268 MB, memory-bound). 30 s would need ~22 000 and ~1 400 steps; the Irgetas
  pilot job decides the real values.
