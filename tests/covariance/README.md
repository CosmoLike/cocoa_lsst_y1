# Covariance tests

## Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#running)
3. [How much does the covariance change the forecast?](#convergence)
4. [Which errors can the component tests catch?](#checks)
5. [Reading a run and resuming it](#records)
6. [Appendix · Running on a cluster](#cluster)

## Overview of the tests <a name="the_tests"></a>

A predicted data vector tells us the mean signal in each bin. The covariance
tells us how much the measurements fluctuate together. A small error in a
correlation between two bins can matter if their difference is measured
precisely. The [data-vector tests](../data_vector/README.md) measure errors
in the mean. This suite asks how errors in the covariance affect the
constraints on cosmological parameters.

**Start with the full survey result.** Look at the largest fractional change
in the figure of merit (FoM) in [the convergence table](#convergence).
Then use the [component tests](#checks) to locate a discrepancy. A comparison
of two interfaces can catch an array transposition even when both interfaces
call the same kernel. An independent sum or a known integral can also catch
an error inside that kernel.

## Running the tests <a name="running"></a>

From the activated `Cocoa/` directory, first follow the
[build instructions](../../covariance/README.md#build). The explicit runner
requires covariance support. Standalone pytest skips the optional sector
when the project was compiled without it.

**Check the installation and inputs without computing a full covariance.**

```bash
source projects/lsst_y1/tests/covariance/check_end_to_end.sh
```

**Budget for the full run.** The [production timings](https://github.com/SBU-COSMOLIKE/cocoa-cosmolike-core/blob/lowrank_fftlog/.claude/skills/cosmolike-dev/references/covariance_cli_timing.md)
put a default covariance on the scale of minutes. The refined matrices can
take substantially longer. Allow time for the full Highest derivative
calculation and four matrices. On four or more ranks the matrices can run
concurrently. The input check above skips both expensive steps.

**Run the component tests and the complete accuracy comparison.** Set the
MPI rank and OpenMP thread counts for the machine. For example, on ten cores
use the following settings.

```bash
export COCOA_RANKS=2 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE
```

```bash
source projects/lsst_y1/tests/covariance/run_end_to_end.sh
```

The runner uses one BLAS thread per process and enables the slower halo
checks. For a standalone run, add `COCOA_HALO_SLOW=1` to the pytest
command to include those checks.

**Run just the component tests and the small numerical checks.**

```bash
python -m pytest projects/lsst_y1/tests/covariance
```

## How much does the covariance change the forecast? <a name="convergence"></a>

### Hold the data-vector derivatives fixed

The [accuracy driver](check_accuracy.py) computes the full 3×2pt derivative
matrix once. Each column gives the change of the mean data vector for a
small change in one cosmological or nuisance parameter. The run keeps the
columns, parameter names, scale-cut indices, finite-difference steps and
Gaussian prior widths in `derivatives/fisher.npz`.

The 29 columns use the [data-vector Fisher ladder](../check_fom_convergence.py)
at **Highest**. CosmoLike uses `accuracyboost=3`, `integration_accuracy=5`
and `nonlimber_accuracyboost=1`. Both non-Limber early exits are off.
CAMB uses `AccuracyBoost=3` and `k_per_logint=75`. The [3×2pt benchmark](../fisher_reference/mcmc_w0wa/3x2pt/benchmark.yaml) has a neutrino mass of
0.06 eV and varies both dark-energy coordinates around ΛCDM. The run uses
the full five-point derivative calculation for all columns. It does not
substitute the subset used to estimate stability in the data-vector test.

The derivative and covariance calculations keep their respective fiducials fixed. The derivatives measure the
response of the survey observables at the data-vector benchmark. The
[production covariance](../../covariance/README.md) uses its own fiducial,
massless neutrinos and zero intrinsic alignment. The same derivative matrix
and the same covariance physics enter each row. Use the **relative FoM
changes** to judge numerical accuracy. The absolute FoMs combine two
fiducials and should not be quoted as a survey forecast.

### Vary two independent numerical controls

`accuracy_boost` refines interpolation tables, radial sampling and multipole
limits together. `integration_accuracy` changes the number of quadrature
nodes within the integration panels. The common settings come from
[default.yaml](../../covariance/default.yaml). CAMB, the binning, the scale
cuts and the physical model stay fixed across the four calculations.

**Table 1.** The two separate refinements show which control matters.
The combined refinement catches changes that appear only when both controls
increase. The same four matrices serve all FoM targets.

| Trial | `accuracy_boost` | `integration_accuracy` | Comparisons made from this row |
| --- | ---: | ---: | --- |
| Default | 1 | 0 | Quadrature, tables and both |
| Quadrature | 1 | 1 | Both |
| Tables | 2 | 0 | Both |
| Both | 2 | 1 | No stricter row is available |

### Check the covariance before solving

The total is the sum of the Gaussian term (G), super-sample covariance
(SSC) and connected non-Gaussian term (cNG). G describes fluctuations from
pairwise field correlations and noise. SSC accounts for fluctuations of the
background density over the footprint. cNG accounts for correlations of
four fields that cannot be reduced to products of pairs.

The real-space matrix has 1,560 rows. Its 26 angular bins repeat for
15 source pairs in each of ξ₊ and ξ₋, 25 lens–source pairs in γₜ and five
lens bins in galaxy clustering. The [M1 mask](../../data/lsst_y1_M1_GGLOLAP0.05.mask)
retains 959 rows. The test checks the pair identities and angular bins
before using those indices on both axes of the covariance.

Each component must be finite and symmetric. Their sum must reproduce the
total. The full total and the submatrix retained after scale cuts must admit
a Cholesky factorization after scaling to unit diagonal. A negative mode in
cNG alone can be physical. A nonpositive mode in the total stops the test.
No mode is clipped and no diagonal term is added to make the solve succeed.

### Read the FoM comparison

For the retained covariance $`C`$, the fixed derivative matrix $`J`$ and
the Gaussian prior precision $`P`$, the calculation solves $`CX=J`$ and
forms

$$
F = J^\mathsf{T} X + P, \qquad
\mathrm{FoM}(a,b) = \frac{1}{\sqrt{\det[(F^{-1})_{a,b}]}} .
$$

The two-parameter submatrix is taken **after** marginalizing over the other
parameters. Inverting only the two target rows and columns would hold the
other parameters fixed. The calculation reports the dark-energy pair
$`(w_0,w_a)`$ and the amplitude–matter pair $`(10^9 A_s,\Omega_m)`$ with
dark energy free and fixed. For the fixed ΛCDM case, remove the two
dark-energy rows and columns from $`F`$ before solving for parameter errors.

For each candidate, divide the FoM of each stricter row in Table 1 by the
candidate's FoM and subtract one. The largest absolute change must be
**strictly below 1%** across the targets and comparisons. Only Default has a stricter
trial in both controls. If Default misses the threshold the run reports
failure. The two single-control rows help identify the source. For example,
agreement between Quadrature and Both tests the table density at level 1.
It cannot establish whether increasing the integration level again would
matter. The tests never change the production defaults.

The same FoM can describe a long narrow ellipse and a rounder one.
`convergence.json` also gives the marginalized standard deviations and
variance ratios along the principal directions of change for each pair.
A ratio of one means unchanged variance in that direction. These diagnostics
help explain the FoM result without additional covariance calculations.

## Which errors can the component tests catch? <a name="checks"></a>

**Table 2.** The smaller cases make it possible to check a physical
identity, change a single option or compute an independent answer.

| If the result looks wrong | What the test compares | Test file |
| --- | --- | --- |
| A factor of two or a noise term appears twice | Gaussian field pairings, shape and count noise, integer multipole weights and white-noise limits | [Primitives](test_covariance_primitives.py) |
| A broad angular bin changes at high multipoles | Full-sky bin averages against polynomial identities and an independent antiderivative | [Projection operators](test_covariance_operators.py) |
| Changing the mask changes the noise unexpectedly | Full-sky and circular footprints, pair area and mask resolution | [Mask](test_covariance_mask.py) |
| The lowest multipoles disagree | FFTLog transforms against analytic integrals, then all-pairs non-Limber spectra against direct spherical-Bessel sums | [FFTLog](test_covariance_fftlog.py), [non-Limber](test_covariance_nonlimber.py) |
| Switching the alignment model changes an unrelated term | The TATT limit at zero tidal torquing, B-mode signs, and invariance of SSC and cNG under Gaussian-only changes | [Intrinsic alignment](test_covariance_ia.py) |
| A low-mass cutoff moves the prediction | Independently summed halo integrals and the low-mass extrapolation of the mass-weighted bias integral against a deeper finite integral | [Halo model](test_covariance_halo.py), [Wynn extrapolation](test_wynn_cosmologies.py) |
| A connected term has the wrong sign or units | Perturbative diagrams, exchanges of the two pairs and high-precision angular integrals | [Perturbation theory](test_covariance_perturbation.py) |
| Off-diagonal correlations disappear | Footprint harmonics, background-density responses, mean subtraction and correlated redshift slices | [Super-sample covariance](test_covariance_ssc.py) |
| Moving between real and Fourier space changes the row order | Dense sums, band rebinning on both axes, packed input and scale cuts applied to the same rows of each component | [Survey assembly](test_covariance_survey.py) |
| Repeating a call changes the answer | Ownership of input and returned arrays, nested interpolation nodes and results across thread counts | [Compiled wrappers](test_covariance_wrappers.py) |
| A command-line setting seems to be ignored | Explicit YAML overrides, independent grid controls, rejection of unsupported inputs and production versus notebook calculations | [Command line](test_command_line.py), [notebook tools](test_notebook_tools.py) |
| An apparently stable FoM hides a bad calculation | Permuted labels, wrong totals, indefinite covariances, incorrect marginalization and a change visible only after joint refinement | [FoM checks](test_fom_accuracy.py) |

The production and notebook comparison uses a small subset of observables.
Several kernel tests use artificial two-bin surveys defined in
[survey_inputs.py](survey_inputs.py) and [halo_inputs.py](halo_inputs.py).
Those calculations isolate individual terms. Table 1 uses the full survey
and its likelihood mask.

## Reading a run and resuming it <a name="records"></a>

The runner prints the folder under `projects/lsst_y1/chains/covariance_tests/`.
It keeps the current calculation separate from the covariance installed in
the likelihood.

| Record inside the run | What to look for |
| --- | --- |
| `summary.txt` | Project and core commits, status and elapsed seconds of each step. Status 0 means success. |
| `logs/<step>.log` | Complete output, including the failing test and assertion. |
| `plan.json` | The derivative setting and the effective grids of the four covariance trials. |
| `derivatives/inputs.json` | The parameter center, native controls, retained rows and derivative archive digest. |
| `matrices/` | G, SSC, cNG, total, coordinates and controls for each trial. |
| `convergence.tsv` and `convergence.md` | FoMs, largest relative change in percent and time in seconds. |
| `convergence.json` | All pairwise comparisons, uncertainty diagnostics and the selected setting. |

Use the printed run folder in place of `RUN_FOLDER`. A completed derivative
step is reused when the covariance calculation resumes.

```bash
source projects/lsst_y1/tests/covariance/run_end_to_end.sh --resume RUN_FOLDER
```

## Appendix · Running on a cluster <a name="cluster"></a>

The [UofA example](run_uofa.sbatch) runs the same end-to-end script. Submit
from the activated `Cocoa/` directory.

```bash
sbatch projects/lsst_y1/tests/covariance/run_uofa.sbatch
```
