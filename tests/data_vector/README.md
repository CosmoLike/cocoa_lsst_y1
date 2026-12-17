# Data-vector and likelihood tests

> [!Warning]
> Some tests may not fit a laptop's memory, even with one MPI process:
> their finest accuracy settings hold tables of tens of GB in every
> process. Check the memory a layout needs before running it, as
> [Before you submit: check the memory](#memory_estimate) explains.

# Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#run_tests)
3. [Numerical accuracy in ΛCDM](#numerical_accuracy)
4. [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
5. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
6. [FoM convergence](#fom-convergence)
7. [Frozen regression and likelihood checks](#frozen_regression)
8. [The sector-ladder cache check](#cache_ladder)
9. [The per-observable multiplier check](#native_multiplier_test)
10. [Setting sequences](#setting_sequences)
11. [The photo-z convention checks](#photoz_conventions)
12. [Baryonic feedback checks](#baryon_checks)
13. [Frozen emulator checks](#advisory_checks)
14. [Scale-cut diagnostics](#scale_cut_diagnostics)
15. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
16. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
17. [The EE2 modification tests](#ee2_tests)
18. [Appendix](#appendix)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project, and look for a few types of bugs. They fall into four categories:

1. **Numerical accuracy.** Finding numerical settings accurate enough for computing
   the data vector in three regions of parameter space:
   - *Fiducial point*: the one parameter point of each example stored in the
     test snapshot (`tests/frozen/`): the values the synthetic data vector
     was made with. In here, the shear calibrations and photo-z shifts sit at the
     centers of their Gaussian priors. The single-point tests run there,
     for example the frozen regression checks, the race-condition (OpenMP
     threading) checks and the fiducial tests of the non-Limber checks. No
     numerical setting is chosen at the fiducial point alone;
   - [*Focused points*](#focused_covariance) come from a joint Fisher
     forecast: 13 inside the joint 68% region and 12 between the 68% and
     95% contours. Joint means in all the sampled parameters together. A
     figure marginalizes the contours to its two plotted parameters, so a
     focused point can lie outside the two-dimensional 95% contour there.
     **The focused points select the so-called MCMC settings**;
   - *Broad points* cover the prior of the parameters with uniform priors.
     **The broad points select the so-called postprocessing settings**
     (here and below, *post* stands for postprocessing).

   A focused draw is kept only when it respects the analysis priors and
   the emulator priors (the range in which the emulators were
   trained). Every focused and broad point also satisfies three bounds:
   - $`\Omega_b h^2 < 0.035`$;
   - $`0.6 \le \sigma_8 \le 1`$;
   - $`\big(10^9 A_s/2.1\big) \,\max_{i=1,\dots,5}\big(b_1^{(i)}/b_{1,\rm fid}^{(i)}\big)^2 \le 8`$.

   Here $`A_s`$ is the amplitude of the primordial scalar power spectrum
   (fiducial $`10^9 A_s = 2.1`$), $`\sigma_8`$ the present-day amplitude of
   the matter fluctuations on $`8\,h^{-1}\,\mathrm{Mpc}`$, $`b_1^{(i)}`$ the
   linear galaxy bias of lens bin $`i`$ (five lens bins, $`i = 1, \dots, 5`$)
   and $`b_{1,\rm fid}^{(i)}`$ its fiducial value.

   Some numerical tests also define the following additional set of points:
   - *Held draws*: broad draws that keep $`\Omega_m`$, $`A_s`$ and the
     linear biases $`b_1^{(1)}, \dots, b_1^{(5)}`$ at the fiducial. They vary
     $`H_0`$, $`\Omega_b`$, $`n_s`$, the NLA parameters $`A_1^1`$ and
     $`A_1^2`$ and the parameters with Gaussian priors. With the clustering
     amplitude $`A_s \big(b_1^{(i)}\big)^2`$ at its fiducial value, their
     accuracy values show what the other parameters do to the accuracy.

   Broad and held draws sample shear calibrations and photo-z shifts from their Gaussian priors.
   Focused draws keep their correlations with the other parameters.

   Any numerical accuracy scan goes through candidate settings in a fixed
   order, generally from the "cheapest" to the most "expensive" (the ordering may not be an exact ranking of runtimes, but general expectations of cost).
   The MCMC setting is the first candidate that passes the accuracy criteria at every focused point.
   The post setting is the first candidate that passes at every broad point of every likelihood,
   among the candidates at least as strict as the MCMC setting, key by key, in the keys the scan compares.

   When scoring every broad point is too expensive, a test decides the
   post setting at the broad point with the largest
   MCMC $`\Delta\chi^2`$, with the optimistic assumption that a setting
   that fixes it also fixes the milder ones.

   CosmoLike's global `accuracyboost` refines many grids and tables at
   once, so raising it is expensive. Several sections therefore test more
   focused settings (for example, the non-Limber checks), aiming to keep
   `accuracyboost` low in both the MCMC and post settings.

2. **Emulators.** The *EMUL2* emulator pipeline is compared
  with CAMB. The pipeline is hybrid because it emulates only the CAMB
  output while CosmoLike still computes the projections.

3. **General checks.** Tests in this category cannot fail; otherwise, any production result is compromised.
    - The likelihood reads its inputs correctly;
    - A change of a parameter or a setting updates the prediction;
    - CFASTPT agrees with the original Python FAST-PT code;
    - The prediction stays the same when the same point is evaluated again
    after other cosmologies. The presence of a race condition or leftover internal cache state
    would invalidate this test.

4. **Sensitivity to physics choices.** The category measures how the
  likelihood changes between sensible physics choices.
    - HMCode2020 and EuclidEmulator2 for the nonlinear matter power spectrum.

The end-to-end run records failed checks and continues with independent
diagnostics. It stops if a required input or result is missing. The
[run guide](#how-the-run-works) lists the steps that must succeed.

Run times in this guide are measured after one warm-up evaluation, and 
they only indicate the cost. 

Only the w0waCDM check uses measured times to select a setting. It
compares the cost of a stricter setting with the first setting that
passes the focused accuracy test. The run measures both on the same
machine, so the upgrade can differ across machines.

Many checks are shared: the same test code runs in several CosmoLike
projects, and only the project's examples, data and settings change. The
CosmoLike core README explains how each shared check works, in its
section "The shared data-vector checks".

Throughout this guide, the word "native" refers to the CosmoLike C
library, as opposed to CAMB and the Python wrappers.

The appendix section [FAQ: What do the terms of this guide mean?](#terms)
defines the terms this guide uses.

## Test input and output <a name="test_io"></a>

The tests do not read the example yamls at the project root, as users often modify them. 
Instead, tests read baseline copies of those examples in `tests/baseline_yamls/`
(`baseline` copies hereafter means these copies). 

A test run writes only into its own run folder,
`chains/data_vector_tests/<run>/`, which the repository does not track.
On a cluster `<run>` is the SLURM job ID; on a laptop it is the start
time, `MMDD-HHMM`. After the run, a user can apply its 
recommended settings to the project yamls (see
appendix section [FAQ: What happens after a cluster run?](#hpc_details)).

Publishing a record or a figure into `tests/` needs an explicit flag,
such as `--install`, `--install-record`, `--write-yamls`, or an
`--output` that names the published folder. The reference store
`tests/data_vector/references/` is the one exception: outside a test
run, a check adds its new entries there, because the store is a cache
keyed and checked by content (the appendix section
[FAQ: What are the stored references and receipts?](#reference_store)).

Passing `--yamls FOLDER` tells pytest to load examples from a different folder with the same layout. 
For example, `--yamls projects/lsst_y1` runs tests against the user's own files. 
To check that their own w0wa MCMC examples use the selected settings,
a user passes each example to `test_w0wa_accuracy.py --validate-production` with `--yaml`.

**Step :one:**: Check one w0wa MCMC example against the selected settings.

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear \
  --validate-production --yaml projects/lsst_y1/mcmc/EXAMPLE_MCMC3.yaml
```

Each run compares the example's numerical settings with the committed selection and lists the settings that differ. 
Without `--yaml`, the command checks the baseline copy instead.

## Regression against a frozen snapshot <a name="test_snapshots"></a>

Development must not drift the results over time. The regression
checks compare results with a saved snapshot of the project, kept in
`tests/frozen/`:

- the $`\chi^2`$ checks of `test_examples.py`, `test_fastpt.py` and
  `test_emul2.py`, at the snapshot's fixed points. They run in a plain
  pytest of this folder and in the fiducial-checks stage of
  [run_end_to_end.sh](run_end_to_end.sh);
- the N-random-models check, which compares its predictions with the
  reference vectors stored in the snapshot (its own stage of the
  end-to-end script).

A $`\chi^2`$ check fails only when the $`\chi^2`$ moves from its frozen
value by 0.2 or more: development may drift the results by less without
a failure. The snapshot holds fully resolved Cobaya
configurations, each with its evaluation point; the data they
read; the reference $`\chi^2`$; and the reference vectors of the points of the section
[Limited N-random-models check in ΛCDM](#nmodels_check). The appendix section
[FAQ: What does this project's snapshot hold?](#frozen_copy) lists the
files, and the appendix section
[FAQ: How can maintainers refresh the snapshot?](#refreeze) rebuilds the
snapshot after a deliberate change.

Many checks read the snapshot. The basic regression
checks of `test_examples.py` use three of its configurations, each one
fixed parameter point with the likelihood and settings of a baseline
example. The configurations are:

1. cosmic shear (`EXAMPLE_EVALUATE1.yaml`)
2. 3×2pt (`EXAMPLE_EVALUATE2.yaml`)
3. 2×2pt (the same 3×2pt example, evaluated with the 2×2pt likelihood).

Each of these configurations has four tests (two categories): 

1. The frozen-reference check computes $`\chi^2`$ at the frozen point and requires it to stay within 0.2 of the value saved in the snapshot.
2. The race-condition (OpenMP threading) check evaluates the fiducial point after nine other cosmologies and requires the same $`\chi^2`$ as a fresh evaluation.

Each category runs with the two intrinsic-alignment models, NLA and TATT.

The CosmoLike core README explains both checks in its section
"Frozen references and the race check".

The TATT variants of the point-set tests draw their own points; the focused ones come from a TATT Fisher.

## How accurate is accurate enough <a name="accuracy_rule"></a>

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested data vector minus the reference
prediction, on the data vector rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

This limit follows the model-validation rules of the DES Y3 methods
paper (Krause et al. 2021, [arXiv:2105.13548](https://arxiv.org/abs/2105.13548),
section "Model Validation"). There, a change of the model that moves the
data vector by $`\Delta\chi^2 < 0.2`$, without refitting, is
considered insignificant. A change with $`\Delta\chi^2 < 1`$ is not
negligible, but it is small enough that importance sampling of the
baseline chain is considered an effective tool to remedy its effect on parameter posteriors. 

The adopted MCMC settings relax the Krause et al. definition in two important aspects. 

  **Aspect 1.**  The $`\Delta\chi^2 < 0.2`$ limit holds at the fiducial point and inside the 95% Fisher contour,
    where the MCMC walkers concentrate their inference.
  
Keeping $`\Delta\chi^2`$ below $`0.2`$ is much harder across the broad prior
than near the fiducial, for a few reasons.

  - The broad points reach parameter values far from the fiducial, where the signal is
    larger, while the covariance stays at its fiducial value. A numerical error
    that is a fixed fraction of the signal then gives a $`\Delta\chi^2`$
    that grows with the square of the signal.
  - At those extreme parameter values more of the signal also comes from
    small scales and high multipoles, where the integration grids and
    the multipole range chosen near the fiducial are least accurate.
  - Extreme parameters can make the data vector computation harder.
    For example, an alignment amplitude that grows steeply with redshift can make the IA
    terms much larger than the lensing signal in the highest-redshift source bins.

  **Aspect 2.** The post settings, applied when the chain is importance-sampled, are chosen
    to bring broad points back to $`\Delta\chi^2 < 0.2`$. Importance sampling has its own limit: 
    it only reweights the points the chain already holds, so it cannot correct a large shift of the posterior,
    which would need points the chain never drew. The chain rarely visits
    the far regions where the MCMC settings fail, so such a shift is not
    expected; a user who is unsure can run the whole MCMC at the post settings (expensive).

## Summary of recommended settings <a name="recommended_settings"></a>

Table 1 lists the settings that change between the MCMC and the
post runs, with one post column for ΛCDM chains and
one for w0waCDM chains, and the setting of the Fisher derivatives, which
the [FoM convergence check](#fom-convergence) selects (Table 23). The
baseline copies (`tests/baseline_yamls/`) state the full settings of each
run. The Cosmolike Core README, FAQ "Which accuracy settings are
available?", explains what each key of Table 1 refines, the CAMB keys
included.

<!-- results: recommended_settings -->
**Table 1.** Recommended MCMC, post and Fisher settings, and the time
of one evaluation relative to the MCMC settings (last three rows). n/a:
the key does not apply, because cosmic shear has no galaxy clustering. A
dash: no record times that ratio.

| Key | Shear, MCMC | Shear, ΛCDM post. | Shear, w0waCDM post. | Shear, Fisher | 3×2pt, MCMC | 3×2pt, ΛCDM post. | 3×2pt, w0waCDM post. | 3×2pt, Fisher |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `accuracyboost` | 1 | 1 | 3 | 2 | 1 | 1 | 3 | 2 |
| `internal_accuracyboost` | 1 | 1 | 2 | 1 | 1 | 1 | 2 | 1 |
| `integration_accuracy` | 0 | 0 | 0 | 4 | 0 | 0 | 0 | 4 |
| `integration_accuracy_ss` | 1 | 4 | 4 | 1 | 1 | 4 | 4 | 1 |
| `integration_accuracy_gs` | n/a | n/a | n/a | n/a | 1 | 1 | 1 | 1 |
| `integration_accuracy_gg` | n/a | n/a | n/a | n/a | 1 | 1 | 1 | 1 |
| `lmax` | 50000 | 50000 | 200000 | 50000 | 65000 | 65000 | 200000 | 65000 |
| `lmax_nonlimber` | n/a | n/a | n/a | n/a | 225 | 225 | 400 | 225 |
| `nonlimber_accuracyboost` | n/a | n/a | n/a | n/a | 1 | 1 | 1 | 1 |
| `nonlimber_tolerance_gg` | n/a | n/a | n/a | n/a | 0.001 | 0.0005 | 0 | 0 |
| `nonlimber_tolerance_gs` | n/a | n/a | n/a | n/a | 0.0002 | 0.0001 | 0 | 0 |
| `pk_z_refinement` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `pk_k_refinement` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `lensing_efficiency_refinement` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `fastpt_refinement` | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `kmax_boltzmann` | 5 | 5 | 40 | 5 | 5 | 5 | 40 | 5 |
| CAMB `AccuracyBoost` | 1.05 | 1.05 | 2 | 2 | 1.05 | 1.05 | 2 | 2 |
| CAMB `k_per_logint` | 10 | 10 | 50 | 50 | 10 | 10 | 50 | 50 |
| CAMB `kmax` | 10 | 10 | 50 | 10 | 10 | 10 | 50 | 10 |
| CosmoLike time (× MCMC) | 1 | – | 5.2 | – | 1 | 1.0 | 5.5 | – |
| CAMB time (× MCMC) | 1 | – | 13 | – | 1 | – | 13 | – |
| CosmoLike + CAMB time (× MCMC) | 1 | – | 13 | – | 1 | 0.99 | 13 | – |

**Notes on Table 1.**

- The Fisher columns keep the MCMC value of every key the FoM ladder
  does not select. No record times them.
- The w0waCDM time ratios: each of the 25 broad w0wa points is timed
  once, in the evaluations that give its Δχ², on the same MPI rank for
  the MCMC and the post settings. The CosmoLike ratio is the ratio of
  the mean times; the CAMB and total ratios are the medians of the
  per-point ratios. The record names the machine and the rank layout.
- The 3×2pt ΛCDM ratios come from the timed call of Table 17. The shear
  ΛCDM column and the ΛCDM CAMB time have no timing record.
- Table 1 reports these time ratios for comparison.
- Every column keeps the physics of the baseline copies: HMCode2020 for
  the nonlinear matter power and $`N_{\rm eff}=3.046`$. The tests do not
  decide which physical prescription is better; the section
  [HMCode2020 and EuclidEmulator2](#halofit_ee2) reports how much such a
  choice changes the likelihood.

**The ΛCDM post columns.** Each key comes from the ΛCDM check
that chooses it: `integration_accuracy_ss` from the native integration
check (Table 2) and the early exits from the non-Limber
transition test (Table 5). The cost diagnostic (Table 17) finds that at
the worst broad point the integration change alone brings
$`\Delta\chi^2`$ below 0.2, so the CAMB, k-range, `lmax` and
`accuracyboost` settings stay at their MCMC values, and the time stays
close to the MCMC time (Table 17). Each change passes in its own check;
the column as a whole is not scored as one setting.

**The w0waCDM post columns.** The CosmoLike keys come from
the native integration check in w0waCDM (Table 18); the CAMB keys and
`kmax_boltzmann` from the last candidate (all raised) of the limited
N-random-models check in w0waCDM (Table 19). Each column is scored as one setting at
the broad w0wa points against the reference of Table 19. The
w0waCDM column is at least as strict, key by key, as the ΛCDM one, so
it also serves ΛCDM chains, at a higher cost.
[Producer](score_w0wa_table1_post.py) ·
[Cosmic shear record](w0wa_accuracy/shear/table1_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/table1_postprocessing.txt)

# Running the tests <a name="run_tests"></a>

One script, [run_end_to_end.sh](run_end_to_end.sh), runs every check of
this guide in a fixed order and writes all its results into one run
folder. Each section's "Running" subsection gives the commands of its own
steps, for a user who wants to rerun one part by hand. Table 33 of the
appendix section [FAQ: What does each file do?](#test_files) lists what
each file of this folder does.

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:**: Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Set the OpenMP threads, the MPI ranks and one BLAS
thread. `OMP_NUM_THREADS` is the threads per rank. The race-condition
checks require at least two threads (four below). The steps that measure times need
five OpenMP threads (or every core of a machine with fewer); their
sections say so. The interactive driver uses `COCOA_RANKS` when set.
Otherwise it uses `SLURM_NTASKS` in a Slurm allocation or two ranks
outside Slurm. Ranks × `OMP_NUM_THREADS` = cores used.

- Linux

      export OMP_NUM_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_RANKS=2 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :three:**: Check the scripts and saved inputs before a long run.
[check_end_to_end.sh](check_end_to_end.sh) checks that every run script
parses and every Python script of the run starts, runs the no-model mode
of the steps that have one, and redraws the plots from the committed
records.

```bash
source projects/lsst_y1/tests/data_vector/check_end_to_end.sh
```

**Step :four:**: Run every check.

```bash
source projects/lsst_y1/tests/data_vector/run_end_to_end.sh
```

The options:

- `--resume DIR`: continue the run folder `DIR`, running only its
  unfinished steps;
- `--with-fisher`: compute the Fisher summaries (stage 1) and the FoM
  screens (stage 8) again;
- `--recompute-references`: recompute the stored reference vectors (the
  appendix section
  [FAQ: What are the stored references and receipts?](#reference_store));
- `LAST_STAGE=N` (an environment variable): skip every stage numbered
  above `N`.

The run writes only into `projects/lsst_y1/chains/data_vector_tests/<run>/`:
one log per step in `logs/`, the state of each step in `progress.txt`, the
working copies of the yamls in `yamls/`, the run's copy of the published
records in `tests/` and one line per step in `summary.txt`. A failed test is recorded and the run goes on; a failed
setup step stops it. On a cluster, the section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy) submits
the run as one Slurm job; check its [memory](#memory_estimate) first.

The appendix section [FAQ: What does the end-to-end run do?](#run_stages)
lists the stages of the run and the scripts of each.

## Running only the pytest checks <a name="run_pytest"></a>

pytest collects the `test_*.py` files of this folder, including the long
N-random-models check and the EMUL2 against CAMB comparison.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
race-condition checks need at least two threads.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run every pytest check of this folder.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector
```

`-s` shows the diagnostics a check prints and `-v` prints the name and
status of each test. The scans of stages 2, 5 and 6 are scripts, not
pytest tests, so this command does not select settings; the broad native
integration scan runs only with `COCOA_TEST_NATIVE_SCAN=1` (the section
[Running the native integration check](#native_integration_running)).

# Numerical accuracy in ΛCDM <a name="numerical_accuracy"></a>

The checks of this group measure the numerical accuracy of the
project's settings: each compares a prediction at candidate settings
with a much more accurate reference and scores the
difference.

**How the checks build on one another**

1. Test line-of-sight integration settings (section [Native integration accuracy in ΛCDM](#native_integration_accuracy)).
2. Test non-Limber settings (section [The non-Limber checks in ΛCDM](#nonlimber_checks)).
3. Test the lookup-table grids one at a time (section [Grid checks in ΛCDM](#grid_checks)).
4. Test several non-line-of-sight-integration related settings together (section [Limited N-random-models check in ΛCDM](#nmodels_check)).

The section [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
repeats this series of checks with $`w_0`$ and $`w_a`$ parameters free.

## Native integration accuracy in ΛCDM <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight that CosmoLike computes as a weighted sum at a
finite number of fixed Gauss–Legendre nodes in comoving distance. This section tests only these integrations. The
CosmoLike core README explains the shared mechanism in its section
"Accuracy checks".

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. They use the MCMC settings of the baseline copies.

The key `integration_accuracy` sets the global integration level $`L`$.
Raising the level increases the number of nodes in every radial
integral, following a fixed ladder for each observable. On top of the
global level, one key per observable multiplies its node count (Table 2):

- `integration_accuracy_ss`: cosmic shear (ss, source–source);
- `integration_accuracy_gs`: galaxy–galaxy lensing (gs, lens galaxies–source);
- `integration_accuracy_gg`: galaxy clustering (gg).

An observable $`X`$ (ss, gs or gg) then integrates with

```math
N_X = \left\lceil N_L(X)\, f_X \right\rceil
```

nodes, where $`N_L(X)`$ is the ladder value of $`X`$ at level $`L`$, $`f_X`$
the value of `integration_accuracy_X`, and $`\lceil\cdot\rceil`$ rounds up
to an integer. For example, `integration_accuracy: 2` with `integration_accuracy_gs: 4` 
gives galaxy–galaxy lensing $`N_2(\mathrm{gs}) \times 4`$ nodes.

<!-- results: native_integration -->
**Table 2.** Integration settings of the native integration check and
their largest $`\Delta\chi^2`$ against the reference. The last column
gives the distance of the reference from the finer reference (higher
settings): a small value shows that the reference has converged. An
empty cell: the column's setting is the reference, so the distance is
not defined. A dash: not in a record.

|  | MCMC | Post | Reference | Finer reference |
| --- | --- | --- | --- | --- |
| `integration_accuracy` | 0 | 0 | 7 | 7 |
| `integration_accuracy_ss` | 1 | 4 | 2 | 4 |
| `integration_accuracy_gs` | 1 | 1 | 2 | 4 |
| `integration_accuracy_gg` | 1 | 1 | 2 | 4 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 1.5×10⁻³ | – |  | 9.1×10⁻¹² |
| Cosmic shear, TATT | 1.8×10⁻³ | – |  | 1.1×10⁻¹¹ |
| 3×2pt, NLA | 2.1×10⁻³ | – |  | 1.2×10⁻¹¹ |
| 3×2pt, TATT | 2.9×10⁻³ | – |  | 1.8×10⁻¹¹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 3.18 | 0.013 |  | 2.6×10⁻⁸ |
| Cosmic shear, TATT | 12.64 | 0.029 |  | 1.4×10⁻⁷ |
| 2×2pt, NLA | 1.3×10⁻³ | 1.3×10⁻³ |  | 2.4×10⁻¹⁴ |
| 2×2pt, TATT | 1.3×10⁻³ | 1.3×10⁻³ |  | 4.9×10⁻¹⁴ |
| 3×2pt, NLA | 4.51 | 0.014 |  | 3.0×10⁻⁸ |
| 3×2pt, TATT | 13.28 | 0.031 |  | 1.5×10⁻⁷ |

The scan stops at the first candidate that passes at the focused points,
so the post setting has no focused-point value. The broad-point scan
requires the reference to agree with the finer reference at every
point; its record gives that distance.

### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The focused and broad draws vary the cosmology and the
nuisance parameters together. The points are drawn once, from a fixed
seed that the test saves, and every candidate integration setting is
evaluated at these same points, so a difference between two
candidates comes from the setting alone. 

<img src="figures/test_points.png" width="900" alt="LSST Y1: focused and broad test points over the Fisher 68% and 95% regions, cosmic shear below and 3x2pt above the diagonal">

**Figure 1.** Focused and broad points of the native integration check
in ΛCDM, in the cosmological parameters and the NLA alignment
parameters $`A_1^1`$ and $`A_1^2`$. Cosmic shear is shown in the lower triangle,
and 3×2pt in the upper triangle. Gray: the 68% and 95% regions of each
probe's Fisher forecast. Both likelihoods use the same broad points,
so both triangles show them. Shaded: what
the prior excludes inside the axis ranges.

The focused points of each probe are saved in `tests/fisher_reference/lcdm_forecast/`:

- cosmic shear: [focused_native_shear.npz](../fisher_reference/lcdm_forecast/focused_native_shear.npz);
- 3×2pt: [focused_native_3x2pt.npz](../fisher_reference/lcdm_forecast/focused_native_3x2pt.npz).

The records give the Δχ² at each focused point:

- cosmic shear: [NLA](figures/focused_shear_nla.txt) ·
  [TATT](figures/focused_shear_tatt.txt) ·
  [focused selection](figures/focused_native_selection_shear.txt);
- 3×2pt: [NLA](figures/focused_3x2pt_nla.txt) ·
  [TATT](figures/focused_3x2pt_tatt.txt) ·
  [focused selection](figures/focused_native_selection_3x2pt.txt).

The broad points are saved in
[tests/fisher_reference/3x2pt/prior_25_joint.txt](../fisher_reference/3x2pt/prior_25_joint.txt)
(Figure 1). Every likelihood (cosmic shear, 2×2pt and 3×2pt, with NLA
and with TATT) is evaluated at these points, in ΛCDM
($`w_0 = -1`$, $`w_a = 0`$). The records give the Δχ² at each broad point:

- the [selection record](figures/native_integration_selection.txt);
- cosmic shear: [NLA](figures/native_integration_shear_nla.txt) ·
  [TATT](figures/native_integration_shear_tatt.txt);
- 2×2pt: [NLA](figures/native_integration_2x2pt_nla.txt) ·
  [TATT](figures/native_integration_2x2pt_tatt.txt);
- 3×2pt: [NLA](figures/native_integration_3x2pt_nla.txt) ·
  [TATT](figures/native_integration_3x2pt_tatt.txt).

### Finding the MCMC and Post integration settings <a name="native_setting_scan"></a>

For each model and setting that needs a fresh calculation, one rank
times the first ten broad points in order after a warm-up. For the remaining 15 points,
each rank runs CAMB once per model and assigned point. CosmoLike then
evaluates the different quadratures with that same power spectrum.
Changing the global level also recalculates the mean redshift of each
lens bin.

The scan orders the candidates by the number of integration nodes
using the rule in
[Native integration accuracy in ΛCDM](#native_integration_accuracy).
The appendix section
[FAQ: Why do galaxy nodes cost more than shear nodes?](#node_cost)
explains why a galaxy node costs more than a shear node.

<img src="figures/native_integration_candidates.png" width="900" alt="LSST Y1: 20 native settings, worst broad-point errors, and runtime relative to level 7 with local multipliers of 2">

**Figure 2.** The native settings: largest error at the broad
points (upper panel) and change of the mean
CosmoLike time relative to level 7 with local multipliers of 2 (lower
panel). The candidates are drawn in the order the selection goes
through them, from the fewest Gauss–Legendre nodes to the most. The
gray band marks the setting selected for postprocessing. A marker above the 0.2 line means that
at least one broad point fails, not that every point fails.
[Selection record](figures/native_integration_selection.txt)

The section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost) tests the selected
settings together with the other numerical settings at one point of the
N-random-models check, the broad 3×2pt point with the largest MCMC
distance. The MCMC settings pass at every focused point, so a failure at
this far-out point does not require raising them.

> [!Warning]
> The reference and finer-reference integration settings need far more
> memory than the MCMC settings:
>
> - On a cluster node, run the steps that compute these references with
>   fewer MPI ranks and more OpenMP threads per rank, and request the
>   node's whole memory. A job that Slurm stops with `OUT_OF_MEMORY`
>   needs fewer ranks per node and a longer time limit.
> - On a laptop, run these steps with one or two ranks.
>
> The largest table is the galaxy–galaxy lensing table
> (`C_gs_tomo_limber_work` in `cosmolike/cosmo2D.c`). Each MPI rank holds
> 10 × (lens bins) × (multipoles) × (nodes) double-precision numbers in
> it. At integration level 7 each radial panel holds 8,192
> Gauss–Legendre nodes, times the observable's multiplier, and a lens
> bin can use two panels.
>
> With multiplier 4 that is 5.2 MB per lens bin and multipole: five lens
> bins and a thousand multipoles need 26 GB per rank for this table alone.

### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Steps :three: and :four: measure times, so they
use five OpenMP threads (or every core of a machine with fewer) and one
BLAS thread; the cost search of Step :three: refuses another count. Step
:two: accepts any count.

**Step :one:**: Set the OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the MCMC settings at the focused points of the
four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:**: Compare the cost and accuracy of the MCMC and
post settings on the focused and broad point sets.

```bash
COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py -k test_native_cost_search
```

The search scores the candidates of each probe at its focused points
and at the broad points, against the reference of Table 2. The reports
`cost_shear.txt` and `cost_3x2pt.txt` record the native likelihood
costs for NLA and TATT, in `projects/lsst_y1/chains/native_integration/`.

**Step :four:**: Measure the targeted tail errors and native costs.

```bash
COCOA_TEST_NATIVE_SCAN=1 python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `projects/lsst_y1/chains/native_integration`.

**Step :five:**: Redraw Figure 2 from a saved selection table,
`native_integration_selection.txt`. Step :four: writes it to
`projects/lsst_y1/chains/native_integration`; an end-to-end run writes
it to `projects/lsst_y1/chains/data_vector_tests/JOB_ID/tests/data_vector/figures`
(replace the folder in the command below). Run one of these alternatives.

From the table of Step :four:, into `projects/lsst_y1/chains/generate_native_integration_figure/`:

```bash
python projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \
  projects/lsst_y1/chains/native_integration
```

The figure and a copy of its table go to that folder. Without an
argument, the script draws the published table of
`tests/data_vector/figures` into the same folder.

The published Figure 2 (developers), into its own folder:

```bash
python projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \
  --output projects/lsst_y1/tests/data_vector/figures
```

## The non-Limber checks in ΛCDM <a name="nonlimber_checks"></a>

CosmoLike projects the three-dimensional power spectrum onto the
angular power spectra $`C_\ell^{ij}`$ of two tomographic bins $`i`$
and $`j`$. Each bin enters through its radial kernel $`W^i(\chi)`$, a
function of the comoving distance $`\chi`$: the lens galaxy density of
a lens bin, or the lensing efficiency of a source bin. In clustering,
redshift-space distortions and magnification add kernels that are
projected the same way. The exact
projection of a spectrum that separates as
$`P(k,z)=D^2(z)\,P_{\rm lin}(k)`$, with $`D`$ the growth factor,
integrates over every wavenumber with spherical Bessel functions
$`j_\ell`$:

```math
C_\ell^{ij,\,\rm exact}\big[P_{\rm lin}\big] = \frac{2}{\pi}\int dk\,k^2\,P_{\rm lin}(k)\,
\Delta_\ell^i(k)\,\Delta_\ell^j(k),
\qquad
\Delta_\ell^i(k) = \int d\chi\,W^i(\chi)\,D(\chi)\,j_\ell(k\chi).
```

Here $`\ell`$ is the multipole, $`P_{\rm lin}(k)`$ the linear matter power
spectrum at $`z = 0`$, $`D(\chi)`$ the growth factor at the redshift of
distance $`\chi`$ (normalized to $`D = 1`$ at $`z = 0`$), and
$`\Delta_\ell^i(k)`$ the projection of bin $`i`$ at wavenumber $`k`$. The
$`k`$ integral runs over all wavenumbers and the $`\chi`$ integral over
the distances where $`W^i`$ is nonzero.

The Limber approximation keeps only the wavenumber
$`k=(\ell+1/2)/\chi`$ at each distance:

```math
C_\ell^{ij,\,\rm Limber}\big[P\big] = \int d\chi\,\frac{W^i(\chi)\,W^j(\chi)}{\chi^2}\,
P\!\left(\frac{\ell+1/2}{\chi},\,z(\chi)\right).
```

It replaces the double integral over $`k`$ and $`\chi`$ with one
integral over $`\chi`$, and it is accurate at high multipoles and for
broad kernels. At
low multipoles CosmoLike can instead use a non-Limber calculation, the
FKEM method. The exact projection needs a separable spectrum, and only
the linear part of the full spectrum $`P`$ is separable; FKEM projects
that part exactly and adds the rest in Limber:

```math
C_\ell^{ij,\,\rm FKEM} = C_\ell^{ij,\,\rm exact}\big[P_{\rm lin}\big]
+ C_\ell^{ij,\,\rm Limber}\big[P\big] - C_\ell^{ij,\,\rm Limber}\big[D^2 P_{\rm lin}\big].
```

At high multipoles the exact projection of the linear part tends to
its Limber projection, the first and last terms cancel, and FKEM tends
to Limber. Two criteria decide where
each spectrum switches from FKEM to Limber: `lmax_nonlimber`, written
$`\ell_{\max,\rm NL}`$ in equations, and the early exits; the section
[The non-Limber to Limber transition](#nonlimber_projection) explains
both.

Five tests check whether the non-Limber calculation is needed, where it
switches to Limber, and the calculation itself:

1. [**Limber at every multipole**](#nonlimber_fiducial): measures the
   change of the fit at the focused and broad points when Limber
   replaces the non-Limber calculation at every multipole, for clustering
   and galaxy–galaxy lensing separately.
2. [**The non-Limber to Limber transition**](#nonlimber_projection):
   chooses `lmax_nonlimber` and the early exits for MCMC and for postprocessing
   on the N-random-models points.
3. [**Low-rank clustering**](#nonlimber_lowrank):
   compares FKEM with the low-rank SVD engine in clustering, at the
   3×2pt fiducial and at points with free quadratic bias, where the two
   engines treat the
   non-separable part of the galaxy power spectrum differently.
4. [**The radial endpoint**](#nonlimber_endpoint):
   moves the maximum redshift of the non-Limber radial grid and checks
   that only its range changes.
5. [**Radial grid density**](#nonlimber_density):
   varies the density of the non-Limber radial grid,
   `nonlimber_accuracyboost`, on the N-random-models points and chooses
   it for MCMC and for postprocessing.

The CosmoLike core README explains the shared mechanism in its section
"Non-Limber checks".

### Recommended non-Limber settings <a name="nonlimber_recommended"></a>

Each non-Limber check keeps the settings it does not vary at their MCMC
values: the integration keys, the CAMB settings, `kmax_boltzmann`,
`lmax`, `accuracyboost` and the other non-Limber keys. Two checks set
the non-Limber maximum multipole and turn the early exits off. For the
low-rank SVD engine, `nonlimber_lowrank_lmax` takes the value of
`lmax_nonlimber`:

    quadratic-bias study:
      lmax_nonlimber: 250
      nonlimber_tolerance_gg: 0
      nonlimber_tolerance_gs: 0
    endpoint test:
      lmax_nonlimber: 200
      nonlimber_tolerance_gg: 0
      nonlimber_tolerance_gs: 0

<!-- results: nonlimber_recommended -->
**Table 3.** Recommended non-Limber settings for MCMC and for
postprocessing, and the subsection that tests each.

| Setting | What it controls | MCMC | Post | Tested in |
| --- | --- | ---: | ---: | --- |
| `adopt_limber_gs` | galaxy–galaxy lensing: Limber everywhere (1) or FKEM until the switch (0) | `0` | `0` | [Limber at every multipole](#nonlimber_fiducial) |
| `adopt_limber_gg` | clustering: Limber everywhere (1) or FKEM until the switch (0) | `0` | `0` | [Limber at every multipole](#nonlimber_fiducial) |
| `lmax_nonlimber` | highest multipole of the non-Limber calculation | `225` | `225` | [Transition](#nonlimber_projection) |
| `nonlimber_tolerance_gg` | early exit of clustering | `0.001` | `0.0005` | [Transition](#nonlimber_projection) |
| `nonlimber_tolerance_gs` | early exit of galaxy–galaxy lensing | `0.0002` | `0.0001` | [Transition](#nonlimber_projection) |
| `nonlimber_lowrank_gg` | clustering engine: FKEM (0) or low-rank SVD (1) | `0` | `0` | [Low-rank clustering](#nonlimber_lowrank) |
| `nonlimber_accuracyboost` | radial grid density | `1` | `1` | [Radial grid density](#nonlimber_density) |
| `nonlimber_zmax` | radial grid end (redshift) | `4.5` | `4.5` | behavior only, not the accuracy of 4.5: [Radial endpoint](#nonlimber_endpoint) |

### Limber at every multipole <a name="nonlimber_fiducial"></a>

This check decides whether MCMC and postprocessing need the non-Limber
calculation. It tests the observables with a Limber switch in
Table 3: galaxy–galaxy lensing (`adopt_limber_gs`) and galaxy
clustering (`adopt_limber_gg`). Cosmic shear always uses Limber.

The check uses the 3×2pt likelihood. It runs at all focused points and
at all broad and held points of the section
[Cosmologies and nuisance parameters](#nonlimber_tolerance_points). At
each point, the reference is the MCMC prediction with the non-Limber
calculation for both observables. The check then sets one switch to
`1`. That observable uses Limber at every multipole; the other settings
stay at their MCMC values. The change of the prediction is scored as
Δχ².

CosmoLike runs CAMB once per point, and the Limber evaluations
reuse that cosmology. At each point the check also verifies the state.
Each Limber prediction must differ from the reference. Restoring both
switches must give the reference back bit for bit.

**Decision rule.** The non-Limber calculation is on by default; the
check turns it off for an observable only when Limber passes at every
point. A single failing point is enough to keep it on:

- MCMC needs the non-Limber calculation for an observable when
  $`\Delta\chi^2 \geq 0.2`$ at any focused point.
- Postprocessing needs it when $`\Delta\chi^2 \geq 0.2`$ at any broad
  or held point. It also needs it when MCMC needs it, because the post
  setting is at least as strict as the MCMC setting.

Galaxy clustering, with its narrow lens kernels, is expected to need
the non-Limber calculation. For galaxy–galaxy lensing the answer can
change across the prior. The broad and held points find such a case
when the focused points pass.

<!-- results: limber_every_multipole -->
**Table 4.** Limber at every multipole for one observable, against the
non-Limber calculation at the MCMC settings. Each row gives the points,
the largest Δχ², the number of points that fail and the decision.

| Observable | Points | Max $`\Delta\chi^2`$ | Points with $`\Delta\chi^2 \geq 0.2`$ | Non-Limber calculation needed |
| --- | --- | ---: | ---: | --- |
| Galaxy–galaxy lensing | 25 focused | 2.00 | 25 | MCMC: yes |
| Galaxy–galaxy lensing | 50 broad and held | 103 | 49 | Post: yes |
| Galaxy clustering | 25 focused | 151 | 25 | MCMC: yes |
| Galaxy clustering | 50 broad and held | 819 | 50 | Post: yes |

The pytest classes `TestNonLimberGG` and `TestNonLimberGGL` stay as
regression checks at the fiducial point. They pin the Δχ² of each
observable there and check that only its block of the data vector
changes. The section
[Running the non-Limber checks](#nonlimber_running) gives their
commands.

#### Running the check <a name="nonlimber_limber_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Score the focused points. They give the MCMC decision.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_limber_scan.py --bank focused
```

**Step :three:**: Score the broad and held points. They give the post
decision. The run reads the MCMC decision from the focused record in
the same folder.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_limber_scan.py --bank broad
```

The records go to `projects/lsst_y1/chains/nonlimber_limber_scan/`.
Each lists the Δχ² of each point and ends with its decision: `0` keeps
the non-Limber calculation, `1` uses Limber at every multipole.

```text
# selected MCMC setting: adopt_limber_gs 0, adopt_limber_gg 0
# selected postprocessing setting: adopt_limber_gs 0, adopt_limber_gg 0
```

**Step :four:**: Publish both records in `figures/`. This step only
copies them, and prints `CHANGED` when a decision changed.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_limber_scan.py --install
```

The option `--dry-run` scores the first focused point and writes
nothing.

### The non-Limber to Limber transition <a name="nonlimber_projection"></a><a name="nonlimber_tolerance"></a>

Each angular spectrum switches from FKEM to Limber at some multipole,
and two criteria decide where:

- **`lmax_nonlimber`**: the largest multipole at which the
  non-Limber calculation is ever used. Every multipole above it uses
  Limber.
- **The early exits**, `nonlimber_tolerance_gg` (clustering) and
  `nonlimber_tolerance_gs` (galaxy–galaxy lensing): below $`\ell_{\max,\rm NL}`$, the
  code computes the multipoles in blocks of 16 and compares each block
  with Limber. Once a lens bin, or a lens–source pair, agrees with
  Limber within the tolerance, its remaining blocks use Limber, even
  below $`\ell_{\max,\rm NL}`$. A tolerance of 0 turns the early exit off.

Raising `lmax_nonlimber` and lowering the tolerances increase accuracy and
runtime. This test measures how each combination changes Δχ² and chooses
both criteria for MCMC and for postprocessing.

Two details of the early exits matter for these checks. A parameter
change can move the switch by one block, which puts a small step into
the prediction (the section [FoM convergence](#fom-convergence) tests
what that step does to a Fisher derivative). And when CosmoLike's
`accuracyboost` is above one, the code divides each nonzero tolerance
by $`1+2(\texttt{accuracyboost}-1)`$. Fourier data vectors always
compute their full multipole range.

Two checks measure `lmax_nonlimber` and the early exits:

- **Settings scan** (`nonlimber_settings_scan.py`) chooses them. It
  scores each `lmax_nonlimber` and tolerance combination against the reference,
  $`\ell_{\max,\rm NL}=800`$ with both early exits off. It also compares
  $`\ell_{\max,\rm NL}=600`$ with the reference to check convergence.
- **Joint refinement** (`nonlimber_joint_refinement.py`) attributes the
  error of the MCMC setting. It compares the MCMC setting with level 7
  at $`\ell_{\max,\rm NL}=400`$ with both early exits off, and refines the integration
  level and `lmax_nonlimber` one at a time, so each row of Table 6 gives one
  share of the error.

#### Cosmologies and nuisance parameters <a name="nonlimber_tolerance_points"></a>

Both checks use the focused, broad and held 3×2pt points of the section
[Limited N-random-models check in ΛCDM](#nmodels_check). The joint
refinement adds boundary points near the prior edge
$`\Omega_m = 0.475`$, where the non-Limber projection is hardest
(Figure 3).
[Boundary points](figures/nonlimber_cap_reference.json)

<img src="figures/nonlimber_tolerance_points.png" width="750" alt="LSST Y1: the N-random-models points and the three boundary points of the non-Limber tolerance checks">

**Figure 3.** The points of the settings scan and the joint
refinement over the ΛCDM 3×2pt Fisher regions: the N-random-models
points of Figure 7 and the boundary points (stars). [Generator](plot_nonlimber_points.py)

#### Finding the MCMC and postprocessing non-Limber settings <a name="nonlimber_tolerance_results"></a>

The settings scan walks the candidates in a fixed order: first by the
number of early exits turned off (fewest first), then by `lmax_nonlimber`
(lowest first), then by the tolerances (largest first). The order
stands for the expected cost; it is not a measured ranking. The scan
selects with the rule of the [Overview](#the_tests). "At least as
strict" means `lmax_nonlimber` no lower and tolerances no larger. The
post setting must pass at the held points as well as at the
broad points.

<!-- results: nonlimber_settings_scan -->
**Table 5.** The settings scan of `lmax_nonlimber` and the early exits.
Each row gives a setting, the points it is scored at and its largest
Δχ² against the reference (`lmax_nonlimber: 800`, both early exits
off). A setting is $`\ell_{\max}`$, the value of `lmax_nonlimber`, and the
early-exit tolerances gg (clustering) and gs (galaxy–galaxy lensing).
In parentheses: the number of points at or above 0.2. The stability
rows give the distance of `lmax_nonlimber: 600` from the reference.
[Focused selection](figures/nonlimber_settings_scan_focused.txt) ·
[Broad comparison](figures/nonlimber_settings_scan.txt)

| Setting | Points | Max $`\Delta\chi^2`$ |
| --- | --- | ---: |
| MCMC: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 25 focused | 0.015 |
| MCMC: $`\ell_{\max}=225`$, gg 0.001, gs 0.0002 | 50 broad and held | 0.30 (2) |
| Post: $`\ell_{\max}=225`$, gg 0.0005, gs 0.0001 | 50 broad and held | 0.15 (0) |
| $`\ell_{\max}=600`$, both exits off (stability) | 25 focused | 6.2×10⁻⁴ |
| $`\ell_{\max}=600`$, both exits off (stability) | 50 broad and held | 5.4×10⁻³ |

**How to read Table 5.** The MCMC row must stay below 0.2 at every
focused point. The post row is the least strict setting at least as
strict as the MCMC one that stays below 0.2 at every broad and held
point; the broad record names it and Table 3 lists both settings. The
stability rows give the distance of $`\ell_{\max,\rm NL}=600`$ from the reference,
which must stay far below 0.2 for the reference to count as converged.

#### The joint refinement <a name="nonlimber_joint"></a>

The joint refinement measures whether `lmax_nonlimber` or the integration level
dominates the error of the MCMC setting. Its reference is integration
level 7 at $`\ell_{\max,\rm NL}=400`$ with both early exits off.

<!-- results: joint_refinement -->
**Table 6.** The joint refinement. Each row compares a setting with the
reference, or two settings with each other, and gives the largest Δχ²
at the broad and held points (with its row of the record) and at the
boundary points. $`\ell_{\max}`$ in the rows is `lmax_nonlimber`.
[Producer](nonlimber_joint_refinement.py) ·
[Record](figures/nonlimber_cap_reference.txt) ·
[Scores](figures/nonlimber_cap_reference.json) ·
[Vectors and precision](figures/nonlimber_cap_reference.npz)

| Comparison | 50 broad and held | 3 boundary |
| --- | ---: | ---: |
| The MCMC setting against the reference | 1.08 (row 25) | 4.46 |
| $`\ell_{\max}`$ only: $`\ell_{\max}=225`$ with the MCMC early exits against the reference, both at level 7 | 0.30 (row 13) | 0.196 |
| Level only: level 0 against level 7, both at $`\ell_{\max}=225`$ with the MCMC early exits | 0.89 (row 25) | 4.08 |
| Level only: level 0 against level 7, both at $`\ell_{\max}=400`$ with exits off | 0.89 (row 25) | 4.08 |

<!-- results: joint_refinement_boundary -->
**Table 7.** The most sensitive of the boundary points: Δχ² of
$`\ell_{\max,\rm NL}=225`$ with the MCMC early exits against settings with higher
$`\ell_{\max,\rm NL}`$ and both early exits off, all at the MCMC integration level 0.
$`\ell_{\max}`$ in the rows is `lmax_nonlimber`.
[Record](figures/nonlimber_cap_reference.txt)

| Compared with | Δχ² of $`\ell_{\max}=225`$ |
| --- | ---: |
| $`\ell_{\max}=400`$ | 0.21 |
| $`\ell_{\max}=500`$ | 0.199 |
| $`\ell_{\max}=600`$ | 0.22 |
| $`\ell_{\max}=600`$, `nonlimber_accuracyboost` 2 | 0.24 |

**How to read Tables 6 and 7.** The first row of Table 6 is the whole
error of the MCMC setting. The cap-only row and the two level-only rows
split it: the larger of them names the control that carries the error.
A change of the integration level changes every block of the data
vector, cosmic shear included, so the level-only rows also contain the
cosmic-shear part of the native integration error (Table 2). Table 7
shows, at the boundary point most sensitive to `lmax_nonlimber`, the MCMC
$`\ell_{\max,\rm NL}`$ with its early exits against every higher $`\ell_{\max,\rm NL}`$,
all at the MCMC level. The record does not score the post setting.

### Low-rank clustering <a name="nonlimber_lowrank"></a>

The two clustering engines differ in which part of the galaxy power
spectrum $`P_g(k,z)`$ they project exactly. FKEM (equation in the
section [The non-Limber checks in ΛCDM](#nonlimber_checks), with
$`P = P_g`$) projects only its linear part,
$`b_1^2 D^2(z)\,P_{\rm lin}(k)`$ with linear bias $`b_1`$, exactly;
everything else, nonlinear growth included, enters only through the
Limber terms.

The low-rank engine instead factorizes the full spectrum of each lens
bin with a singular-value decomposition truncated at rank $`R`$,

```math
\sqrt{P_g(k,z)} \approx \sum_{r=1}^{R} u_r(k)\,v_r(z),
```

where $`r`$ counts the $`R`$ terms and the functions $`u_r(k)`$ of
wavenumber and $`v_r(z)`$ of redshift come from the decomposition of
the tabulated spectrum. The engine projects each separable term
exactly, so no term needs the Limber hand-off below its maximum
multipole. With linear bias only, the two engines differ by FKEM's
Limber treatment of the nonlinear matter power.

A second-order bias $`b_2`$ adds terms such as
$`b_1 b_2 P_{\delta,\delta^2}(k,z)`$, where $`P_{\delta,\delta^2}`$ is the
one-loop cross spectrum of the matter density contrast $`\delta`$ and its
square $`\delta^2`$. These terms grow as $`D^4`$ and do not separate: FKEM computes them only in
Limber, the low-rank engine with the exact projection, up to its rank
truncation.

#### At the fiducial <a name="nonlimber_lowrank_fiducial"></a>

The test computes the 3×2pt NLA fiducial with FKEM and with rank-5
SVD, both at $`\ell_{\max,\rm NL}=225`$, and measures the distance between the two
engines, which must stay below 0.2 (the test output in
[Running the non-Limber checks](#nonlimber_running) prints it). Only the
clustering entries may differ, and switching back to FKEM must recover
the FKEM vector bit for bit. The distance must also agree within 10% with the value stored for
this project, so a code change in either engine shows up even far below
0.2.

#### The quadratic-bias study <a name="nonlimber_bias_study"></a>

The quadratic-bias study tests whether the $`b_2`$ terms, which FKEM
computes only in Limber, change the fit. It
frees $`b_2`$ independently in the five lens bins, with
$`-3<b_2<3`$, and keeps the linear-bias priors and amplitude cuts. At
integration level 0, it compares FKEM with SVD ranks 5 (the rank of the
likelihood yamls) and 16 (the largest they accept). All three use
$`\ell_{\max,\rm NL}=250`$ with both early exits off, so that the distance
measures the engines and not where the early exits switch. The MCMC
`lmax_nonlimber` is 225; Table 8 adds the reference values. Only
clustering changes, and the distance uses the full survey precision.

##### Cosmologies and nuisance parameters <a name="nonlimber_points"></a>

The quadratic-bias study has its own broad and focused points in all
sampled ΛCDM cosmology and nuisance parameters, the second-order biases
$`b_2`$ included (Figure 4). Its focused points come from its own
Fisher matrix, which includes the $`b_2`$ parameters.

The fiducial $`b_2`$ of each bin comes from its linear bias $`b_1`$
through the fit of
[Lazeyras et al. 2016](https://arxiv.org/abs/1511.01096) (Eq. 5.2):

```math
b_2 = 0.412 - 2.143\,b_1 + 0.929\,b_1^2 + 0.008\,b_1^3 .
```

The Fisher matrix approximates the local curvature of the likelihood
around this fiducial, with nonzero bias in every bin; its derivatives
use CosmoLike's `accuracyboost: 2` and `integration_accuracy: 4`.
[Points](figures/nonlimber_bias250/bias_points.npz) ·
[Fisher](figures/nonlimber_bias250/fisher.npz)

<img src="figures/nonlimber_bias_points.png" width="750" alt="LSST Y1: the 25 broad and 25 focused points of the low-rank clustering study over its Fisher regions">

**Figure 4.** The broad and focused points of the quadratic-bias study
over the 68% and 95% regions of its Fisher matrix, in
the cosmological parameters, the NLA alignment parameters and the
second-order biases of lens bins 1 and 5. The axes stop at the study's
prior. [Generator](plot_nonlimber_points.py)

##### Results <a name="nonlimber_lowrank_results"></a>

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias250/bias_comparison.png)

**Figure 5.** Distances between the FKEM and rank-16 SVD clustering
engines, with a free quadratic bias in each lens bin, at the broad and
focused points. The contours apply the priors and marginalize the other
parameters.

To check that the engines also agree at the $`\ell_{\max,\rm NL}`$ values of the
other checks, the study is repeated at $`\ell_{\max,\rm NL}=225`$, $`\ell_{\max,\rm NL}=600`$
and $`\ell_{\max,\rm NL}=800`$. The latter two values
come from the stability check and the reference of the settings scan (the
section [The non-Limber to Limber transition](#nonlimber_projection)).
The study passes when $`\Delta\chi^2<0.2`$ at every focused point; the
broad points are reported. It also scores each engine at each
$`\ell_{\max,\rm NL}`$ value against the same engine at $`\ell_{\max,\rm NL}=250`$.

<!-- results: bias_engines -->
**Table 8.** The engines at each $`\ell_{\max,\rm NL}`$ value, at the focused and broad
points with free $`b_2`$ (written $`\ell_{\max}`$ in the rows). The columns give
the largest Δχ² of three comparisons:

- FKEM against rank-16 SVD (broad: with the number of points at or above 0.2);
- rank 5 against rank 16;
- FKEM against FKEM at $`\ell_{\max,\rm NL}=250`$.

The distances record also gives each SVD engine against itself at
$`\ell_{\max,\rm NL}=250`$. `bias_comparison_cap<cap>.png` draws Figure 5 for each
$`\ell_{\max,\rm NL}`$ value.
[Distances](figures/nonlimber_bias250/bias_comparison.json)

| $`\ell_{\max}`$ | FKEM–SVD 16,<br>focused | FKEM–SVD 16,<br>broad | SVD 5–SVD 16,<br>largest | FKEM against<br>$`\ell_{\max}=250`$, broad |
| --- | ---: | ---: | ---: | ---: |
| 250 | 2.5×10⁻³ | 0.018 (0) | 7.7×10⁻⁴ | – |
| 225 (MCMC) | 2.0×10⁻³ | 0.016 (0) | 2.6×10⁻⁴ | 0.012 |
| 600 | 4.2×10⁻³ | 0.029 (0) | 3.3×10⁻⁵ | 0.033 |
| 800 | 4.6×10⁻³ | 0.031 (0) | 9.8×10⁻⁶ | 0.025 |

Agreement between the engines measures their consistency, not their
absolute accuracy.
[Point coordinates](figures/nonlimber_bias250/bias_points.npz)

### Radial endpoint <a name="nonlimber_endpoint"></a>

Both non-Limber engines, FKEM and the low-rank SVD, integrate over
comoving distance on a grid that ends at a maximum redshift,
`nonlimber_zmax`. The project sets $`z_{\rm max} = 4.5`$; the library
default, restored by a reset of the native state, is 4.0. The endpoint
check tests that the endpoint behaves as a setting of its own:

- it changes the prediction;
- the accuracy settings leave it unchanged;
- a running process gives the same prediction as a new process after
  any sequence of endpoints;
- invalid values stop the run.

It does not measure how accurate $`z_{\rm max} = 4.5`$ is.

The sequence tests run FKEM and rank-5 SVD with NLA and with TATT.
Both limits, `nonlimber_lowrank_lmax` for SVD and `lmax_nonlimber` for FKEM,
are set to 200, so the two engines compute
non-Limber over the same multipoles; with the early exits off, the
switch to Limber cannot move between two evaluations.

**Table 9.** The checks of the endpoint test
(`test_nonlimber_endpoint.py`). "Bit for bit" means exact equality of
every data-vector entry, with no numerical tolerance. The test's pytest run
reports the result of each check.

| Check | Engines | What it verifies |
| --- | --- | --- |
| Endpoint sequence, NLA | FKEM; SVD rank 5 | In one running process the endpoint moves from 4 to 5, then to 4.5, then back to 4. After each move the prediction must equal, entry by entry, the prediction of a new process started directly at that endpoint. So no table computed for an earlier endpoint is reused by mistake. |
| Endpoint sequence, TATT | FKEM; SVD rank 5 | The same sequence and comparison, with TATT intrinsic alignments. |
| The endpoint changes the prediction | FKEM | The predictions at endpoints 4 and 5 must both be finite and must differ, so the setting reaches the calculation. Moving back to 4 must give the first prediction again, entry by entry. |
| Default and accuracy boosts | – | After a reset of the native state the endpoint is the library default, 4.0. An endpoint set to 5.0 must stay 5.0 when `accuracyboost`, `integration_accuracy` and `nonlimber_accuracyboost` are raised: those settings refine the grid but never move its end. |
| Project yaml | – | When the 3×2pt example does not set the endpoint itself, the value must come from the likelihood yaml: 4.5, this project's choice. |
| Invalid values, compiled code | – | Each of 3.999, 3, 0, −1, NaN, +∞ and −∞ is sent to the compiled code in a new process. Each process must stop with an error containing `must be finite and >= 4.0`. |
| Invalid values, notebook wrapper | – | The notebook wrapper must refuse the same seven values with an error before they reach the compiled code, and keep the endpoint it had before (5.0). |

### Radial grid density <a name="nonlimber_density"></a>

Both non-Limber engines integrate over comoving distance on a radial
grid. The key `nonlimber_accuracyboost` sets its density: the grid has
$`511\,m + 1`$ nodes, where $`m`$ is `accuracyboost` ×
`nonlimber_accuracyboost` rounded up to a power of two (a product below
one instead shrinks the grid in proportion). The FFTLog padding grows
with the grid. A denser grid is more accurate and slower. The
early-exit tolerances stay at their MCMC values at every boost of the
scan, and the script stops if they differ.

This test measures how the density changes the fit at the
N-random-models points (the section
[The non-Limber to Limber transition](#nonlimber_tolerance_points)),
with the 3×2pt NLA example. It scores boosts 1, 2 and 4 against the
reference, boost 8; boost 16 checks that the reference has converged.
The selection follows the rule of the [Overview](#the_tests), in the
order 1, 2, 4; as in the transition test, the post setting
must also pass at the held points. Before scoring, the script evaluates boost 1, then 8, then 1
again at the first point: the two boost-1 predictions must be identical,
so no table of one grid is reused on another.

<!-- results: radial_grid_density -->
**Table 10.** Largest Δχ² against boost 8 for each `nonlimber_accuracyboost`,
with the number of points at or above 0.2 in parentheses, and the
mean time of one CosmoLike data-vector computation over the broad and
held points (the record names the machine and the rank layout). The
boost-16 row gives the distance of the finer reference from boost 8.
[Focused record](figures/nonlimber_boost_scan_focused.txt) ·
[Broad record](figures/nonlimber_boost_scan.txt)

| `nonlimber_accuracyboost` | Radial nodes | 25 focused | 50 broad and held | Time [ms] |
| --- | ---: | ---: | ---: | ---: |
| 1 (MCMC and post) | 512 | 2.6×10⁻³ (0) | 0.014 (0) | 122 |
| 2 | 1023 | 8.2×10⁻⁶ (0) | 5.7×10⁻³ (0) | 161 |
| 4 | 2045 | 5.8×10⁻⁸ (0) | 2.4×10⁻⁴ (0) | 247 |
| 8 (reference) | 4089 | – | – | 413 |
| 16 (finer reference) | 8177 | 1.9×10⁻⁹ (0) | 6.1×10⁻⁹ (0) | 733 |

**How to read Table 10.** The MCMC setting is the smallest boost that
stays below 0.2 at every focused point. The post setting is the
smallest that also stays below 0.2 at every broad and held point; the
records name both and Table 3 lists them. The boost-16 row gives the
distance of the finer reference from boost 8, which must stay far below
0.2 for the reference to count as converged.

### Running the non-Limber checks <a name="nonlimber_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
The radial grid density scan and the transition checks measure times
and set five threads in their own first step.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
projection, engine and endpoint checks measure no times, so the thread
count does not change their results.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberGG::test_nonlimber_gg
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
    chi2 = 144.118382  (1.3 s, first evaluation of the model)
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
  delta chi2 report (example2, NLA):
    non-Limber (default): chi2 = 0.009055 (frozen reference 0.009055)
    Limber: chi2 = 144.118382
    delta^T C^-1 delta = 144.194021505 (pinned 144.1940215)
    per lens bin (the bin's block alone):
      lens bin 4              54.35551
      lens bin 3              47.424467
      lens bin 2              26.617921
      lens bin 1              16.147723
      lens bin 0              4.0750312
    ...
PASSED
```

The galaxy–galaxy lensing part of the same output (excerpt):

```text
test_nonlimber.py::TestNonLimberGGL::test_nonlimber_ggl
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
    chi2 = 1.889488  (1.3 s, first evaluation of the model)
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
  delta chi2 report (example2, NLA):
    non-Limber (default): chi2 = 0.009055 (frozen reference 0.009055)
    Limber: chi2 = 1.889488
    delta^T C^-1 delta = 1.88171171193 (pinned 1.881711712)
    per lens-source pair (the pair's block alone):
      (lens 0, source 0)       0.66844597
      (lens 1, source 1)       0.65875059
      (lens 3, source 3)       0.42891711
      (lens 3, source 2)       0.38551555
      (lens 2, source 2)       0.38034656
      ...
PASSED
...
============================== 2 passed in 15.95s ==============================
```

**Run the engine switch** (the section
[Low-rank clustering](#nonlimber_lowrank)). These steps use the threads set at the start of this section.

**Step :one:**: Run the engine switch.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
    chi2 = 0.009055  (steady-state evaluation 1.21 s)
  building model (example2, NLA, low-rank SVD) ...
    chi2 = 0.009148  (steady-state evaluation 1.21 s)
  building model (example2, NLA, FKEM again (round trip)) ...
    chi2 = 0.009055  (steady-state evaluation 1.20 s)
  engine report (example2, NLA, {'nonlimber_lowrank_lmax': 225}):
    FKEM (default): chi2 = 0.009055 (frozen reference 0.009055), 1.21 s
    low-rank SVD: chi2 = 0.009148, 1.21 s
    delta^T C^-1 delta = 0.000235733231393 (pinned 0.0002357332)
PASSED
```

The `delta^T C^-1 delta` line gives the distance between the engines;
the section [At the fiducial](#nonlimber_lowrank_fiducial) states what
the test requires.
[Measurements at level 0](figures/nonlimber_stencil_level0.json)

<details><summary>Reproduce the quadratic-bias study</summary>

These steps use the threads set at the start of this section.

**Step :one:**: Check the model and the priors, with output to a new
directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output /tmp/lsst_bias250
```

**Step :two:**: Check the five quadratic-bias derivatives.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output /tmp/lsst_bias250
```

**Step :three:**: Build the local Fisher matrix.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output /tmp/lsst_bias250
```

**Step :four:**: Draw the broad and focused points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study points --output /tmp/lsst_bias250
```

**Step :five:**: Draw the bounded, marginalized Fisher contours for the
plot.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output /tmp/lsst_bias250
```

**Step :six:**: Compare the engines at those points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output /tmp/lsst_bias250
```

**Step :seven:**: (optional) Double the radial sampling at the two
worst points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study radial --output /tmp/lsst_bias250
```

**Step :eight:**: Redraw the point comparison of Figure 5 from the
saved scores without model evaluations.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output /tmp/lsst_bias250
```

</details>

**Run the endpoint check** (the section
[Radial endpoint](#nonlimber_endpoint)). These steps use the threads set at the start of this section.

**Step :one:**: Run the endpoint check.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

The output (excerpt):

```text
test_nonlimber_endpoint.py::TestNonLimberEndpoint::test_default_and_accuracy_independence
...
========================= 9 passed in 91.84s (0:01:31) =========================
```

**Run the radial grid density scan** (the section
[Radial grid density](#nonlimber_density)).

**Step :one:**: Set five OpenMP threads (or every core of a machine with
fewer) and one BLAS thread. The scan measures times; any count gives the
same Δχ², and five keeps the times comparable between runs.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Run the focused points. They give the MCMC setting.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_boost_scan.py --bank focused
```

**Step :three:**: Run the broad points. The broad run reads the MCMC
setting from the focused record in the same output folder.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_boost_scan.py --bank broad
```

The records go to `projects/lsst_y1/chains/nonlimber_boost_scan/`; the
installed copies are in `figures/`. Each ends with the selected setting:

```text
# selected MCMC setting: nonlimber_accuracyboost 1
# selected postprocessing setting: nonlimber_accuracyboost 1
```

**Run the non-Limber transition checks** (the section
[The non-Limber to Limber transition](#nonlimber_projection)).

**Step :one:**: Set five OpenMP threads per MPI process (or every core
of a machine with fewer) and one BLAS thread. The scans measure times;
any count gives the same Δχ², and five keeps the times comparable
between runs.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Run the settings scan of `lmax_nonlimber` and the early exits
(Table 5).

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/lsst_y1/tests/data_vector/nonlimber_settings_scan.py --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/nonlimber_settings_scan.py --mpi
```

</details>

The scan runs the focused points, then the broad points. It writes
`nonlimber_settings_scan_focused.txt` and `nonlimber_settings_scan.txt`
to `projects/lsst_y1/chains/nonlimber_settings_scan/`.

**Step :three:** (developers): Publish the broad record.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_settings_scan.py \
  --install-record projects/lsst_y1/chains/nonlimber_settings_scan/nonlimber_settings_scan.txt
```

The focused record is published together with the MCMC default, by
`--apply-selection` with `--write-yamls` (the docstring of
[nonlimber_settings_scan.py](nonlimber_settings_scan.py)).

**Step :four:**: Check the configuration of the joint refinement of
`lmax_nonlimber` and the integration level (Tables 6 and 7). `--dry-run` runs
in one process, times one evaluation of every setting at the first
point, prints the plan and the estimated cost, and writes nothing.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --dry-run
```

**Step :five:**: Reproduce the joint refinement. The script writes its
three records to `projects/lsst_y1/chains/nonlimber_joint_refinement/`.
Add `--output-dir projects/lsst_y1/tests/data_vector/figures` to write
the published records.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --mpi
```

</details>

**Step :six:**: Test the native setters of the tolerances, their
bit-for-bit round trip and the restoration of the production values.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k 'TestNonLimberTolerance and not stencil and not handoff and not svd_noise'
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberTolerance::test_1_default_reproduces_native_chi2
  chi2 = 236.073638; production tolerances (gg, gs) = (0.001, 0.0002), expected (0.001, 0.0002)
PASSED
...
```

## Grid checks in ΛCDM <a name="grid_checks"></a>

CosmoLike fills several lookup tables before it integrates along the
line of sight. The global `accuracyboost` refines all of these tables
at once. The grid checks refine one table at a time. If each table
passes on its own, the MCMC and postprocessing settings can keep
`accuracyboost` at its MCMC value.

Each check changes one key (Table 11). The key is an integer that
multiplies the number of intervals of one grid. The grid keeps its
endpoints, so a finer grid contains the nodes of each coarser grid.
The key multiplies the grid that `accuracyboost` sets: raising
`accuracyboost` still refines the grid, and the key refines it further.
The smallest value of the key reproduces the grid of `accuracyboost`
alone, bit for bit.

The checks follow the native integration check. They use its
likelihoods, its points and its selection rule (section
[How accurate is accurate enough](#accuracy_rule)):

- The other settings stay at their MCMC values: the native integration
  keys, the non-Limber keys and the CAMB settings. A difference between
  two candidates therefore comes from the grid alone.
- The MCMC setting is the first candidate that passes at the focused
  points.
- The postprocessing setting is the first candidate, at or after the
  MCMC setting, that passes at the broad points.
- The finer reference scores the reference itself. A reference is used
  only when it agrees with the finer reference.

The points are those of the native integration check (section
[Cosmologies and nuisance parameters](#native_integration_points)):
the focused points of each probe and the broad points that both probes
share.

**Table 11.** The grid keys. Candidates are listed in the order the
selection walks them. The FAST-PT settings are pairs
(`fastpt_refinement`, `internal_accuracyboost`).

| Key | Grid | Likelihoods | Candidates, in order | Reference | Finer reference |
| --- | --- | --- | :---: | :---: | :---: |
| `pk_z_refinement` | redshift nodes of P(k, z) | NLA | 1, 2, 4 | 8 | 16 |
| `pk_k_refinement` | wavenumber nodes of P(k, z) | NLA | 1, 2, 4 | 8 | 16 |
| `lensing_efficiency_refinement` | scale-factor grid of the lensing efficiencies | NLA | 1, 2, 4 | 8 | 16 |
| `fastpt_refinement`, `internal_accuracyboost` | FAST-PT output and convolution grids | TATT | (1, 1), (1, 2), (2, 1), (2, 2), (4, 1) | (8, 1) | (16, 1) |

<img src="figures/accuracy_grid_scans.png" width="900" alt="LSST Y1: largest delta chi2 of each grid refinement against the reference, one panel per grid">

**Figure 6.** The grid checks: the largest Δχ² of each candidate
against the reference, one panel per grid. Blue circles: cosmic shear;
orange squares: 3×2pt. Solid lines with filled markers: the focused
points; dashed lines with open markers: the broad points. The last
entry of each panel gives the distance of the reference from the finer
reference.
The gray line marks the accuracy limit.

The records of a run are
`projects/lsst_y1/chains/accuracy_grid_scan/<effect>_<probe>_<bank>.txt`;
the installed records are
`tests/data_vector/figures/accuracy_grid_<effect>_<probe>_<bank>.txt`.

### Redshift nodes of P(k, z) <a name="grid_pk_z"></a>

CosmoLike receives the linear and nonlinear matter power on a grid of
redshifts and wavenumbers. It interpolates linearly in redshift between
the nodes. The key `pk_z_refinement` multiplies the number of redshift
intervals. CAMB keeps its own redshifts: the finer nodes read the same
CAMB spline at more redshifts.

<!-- results: pk_z_nodes -->
**Table 12.** Redshift nodes of P(k, z): the selected settings and their
largest Δχ² against the reference. An empty cell: the column's
setting is the reference, so the distance is not defined.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `pk_z_refinement`, cosmic shear | 1 | 1 | 8 | 16 |
| `pk_z_refinement`, 3×2pt | 1 | 1 | 8 | 16 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 1.7×10⁻⁵ | 1.7×10⁻⁵ |  | 3.2×10⁻⁹ |
| 3×2pt, NLA | 1.9×10⁻⁵ | 1.9×10⁻⁵ |  | 3.2×10⁻⁹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 0.016 | 0.016 |  | 6.7×10⁻⁶ |
| 3×2pt, NLA | 0.018 | 0.018 |  | 7.4×10⁻⁶ |

### Wavenumber nodes of P(k, z) <a name="grid_pk_k"></a>

The same tables are uniform in the logarithm of the wavenumber, and
CosmoLike interpolates linearly between their nodes. The key
`pk_k_refinement` multiplies the number of wavenumber intervals. CAMB
is unchanged: the finer nodes read the same CAMB interpolator.

<!-- results: pk_k_nodes -->
**Table 13.** Wavenumber nodes of P(k, z): the selected settings and
their largest Δχ² against the reference. An empty cell: the
column's setting is the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `pk_k_refinement`, cosmic shear | 1 | 1 | 8 | 16 |
| `pk_k_refinement`, 3×2pt | 1 | 1 | 8 | 16 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 9.8×10⁻⁷ | 9.8×10⁻⁷ |  | 1.5×10⁻¹⁰ |
| 3×2pt, NLA | 1.1×10⁻⁴ | 1.1×10⁻⁴ |  | 9.0×10⁻⁹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 2.4×10⁻⁵ | 2.4×10⁻⁵ |  | 3.3×10⁻⁹ |
| 3×2pt, NLA | 5.4×10⁻⁴ | 5.4×10⁻⁴ |  | 7.6×10⁻⁸ |

### Scale-factor grid of the lensing efficiencies <a name="grid_lensing_efficiency"></a>

CosmoLike tabulates the lensing efficiency of each source bin on a grid
in the scale factor and interpolates linearly between its nodes. The
key `lensing_efficiency_refinement` multiplies the number of intervals
of this grid. The same grid also sets the scale-factor tables of the
halo model, which lsst_y1 does not use.

<!-- results: lensing_efficiency -->
**Table 14.** Scale-factor grid of the lensing efficiencies: the
selected settings and their largest Δχ² against the reference. An
empty cell: the column's setting is the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `lensing_efficiency_refinement`, cosmic shear | 1 | 1 | 8 | 16 |
| `lensing_efficiency_refinement`, 3×2pt | 1 | 1 | 8 | 16 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, NLA | 3.0×10⁻⁵ | 3.0×10⁻⁵ |  | 2.7×10⁻⁸ |
| 3×2pt, NLA | 6.6×10⁻⁴ | 6.6×10⁻⁴ |  | 5.7×10⁻⁶ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, NLA | 8.3×10⁻⁴ | 8.3×10⁻⁴ |  | 2.7×10⁻⁷ |
| 3×2pt, NLA | 9.5×10⁻⁴ | 9.5×10⁻⁴ |  | 1.3×10⁻⁵ |

### FAST-PT grids <a name="grid_fastpt"></a>

The C FAST-PT code computes the one-loop spectra of the TATT intrinsic
alignments and of the nonlinear galaxy bias. It writes them on an output
grid in the wavenumber, which the projections read by linear
interpolation. The key `fastpt_refinement` multiplies the number of
intervals of this output grid. The key `internal_accuracyboost` sets
the grid of the convolutions as a multiple of the output grid: the
convolution grid has about `internal_accuracyboost` × (output nodes)
nodes, so a higher value is finer. At 1 the two grids are the same grid,
and no spline moves the terms from one grid onto the other. The check
varies both keys together, as pairs.

The reference (8, 1) and the finer reference (16, 1) hold
`internal_accuracyboost` at 1. Their output grids, with 8 and 16 times
the intervals, are already finer than the convolution grid of every
candidate, and the value 1 keeps the single-grid calculation.

Only the TATT likelihoods read these tables, so the check runs on them.
A null check confirms that the NLA likelihoods do not read them: the NLA
likelihood of each probe gives the same data vector, bit for bit, at the
first candidate and at the reference. The record of each run states the
result.

<!-- results: fastpt_grids -->
**Table 15.** FAST-PT grids: the selected settings and their largest
Δχ² against the reference. An empty cell: the column's setting is
the reference.

|  | MCMC | Postprocessing | Reference | Finer reference |
| --- | ---: | ---: | ---: | ---: |
| `fastpt_refinement`, cosmic shear | 1 | 1 | 8 | 16 |
| `internal_accuracyboost`, cosmic shear | 1 | 1 | 1 | 1 |
| `fastpt_refinement`, 3×2pt | 1 | 1 | 8 | 16 |
| `internal_accuracyboost`, 3×2pt | 1 | 1 | 1 | 1 |
| **Largest Δχ², 25 focused points** |  |  |  |  |
| Cosmic shear, TATT | 3.7×10⁻⁸ | 3.7×10⁻⁸ |  | 6.4×10⁻¹⁰ |
| 3×2pt, TATT | 1.1×10⁻⁷ | 1.1×10⁻⁷ |  | 1.4×10⁻⁹ |
| **Largest Δχ², 25 broad points** |  |  |  |  |
| Cosmic shear, TATT | 7.7×10⁻⁴ | 7.7×10⁻⁴ |  | 9.6×10⁻⁷ |
| 3×2pt, TATT | 8.1×10⁻⁴ | 8.1×10⁻⁴ |  | 9.5×10⁻⁷ |

### Running the grid checks <a name="grid_checks_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set five OpenMP threads (or every core of a machine with
fewer) and one BLAS thread. The scans report times only at this thread
count; their accuracy does not depend on the thread count.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Test the keys `pk_z_refinement`, `pk_k_refinement`,
`lensing_efficiency_refinement` and `fastpt_refinement`: the node counts
with `accuracyboost` alone and with each key on top, the refusal of
invalid values, and the return to the same data vector after a change.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_grid_refinements.py
```

**Step :three:**: Check one grid at the first point. The dry run checks
that a change of the key reaches CosmoLike and leaves no state behind,
times each setting once and writes nothing.

```bash
python projects/lsst_y1/tests/data_vector/accuracy_grid_scan.py \
  --effect pk_z --likelihood 3x2pt --bank focused --dry-run
```

The options `--effect` (`pk_z`, `pk_k`, `lensing_efficiency`,
`fastpt`) and `--likelihood` (`shear`, `3x2pt`) select the check.

**Step :four:**: Select the MCMC settings on the focused points. Each
run writes its record to `projects/lsst_y1/chains/accuracy_grid_scan/`.

<details><summary>Linux</summary>

```bash
for effect in pk_z pk_k lensing_efficiency fastpt; do
  for probe in shear 3x2pt; do
    "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
      --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --map-by numa:pe=5 \
      python -m mpi4py projects/lsst_y1/tests/data_vector/accuracy_grid_scan.py \
      --mpi --effect "$effect" --likelihood "$probe" --bank focused
  done
done
```

</details>

<details><summary>macOS (arm)</summary>

```bash
for effect in pk_z pk_k lensing_efficiency fastpt; do
  for probe in shear 3x2pt; do
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/lsst_y1/tests/data_vector/accuracy_grid_scan.py \
      --mpi --effect "$effect" --likelihood "$probe" --bank focused
  done
done
```

</details>

**Step :five:**: Select the postprocessing settings on the broad
points. Repeat Step :four: with `--bank broad`. Each broad run reads
the MCMC setting from the focused record in the same folder.

**Step :six:**: Draw Figure 6 from the records of the run.

```bash
python projects/lsst_y1/tests/data_vector/plot_accuracy_grid_scans.py
```

**Step :seven:** (developers): Install the records into
`tests/data_vector/figures/`.

```bash
python projects/lsst_y1/tests/data_vector/accuracy_grid_scan.py \
  --install projects/lsst_y1/chains/accuracy_grid_scan
```

**Step :eight:** (developers): Redraw the published Figure 6 from the
installed records.

```bash
python projects/lsst_y1/tests/data_vector/plot_accuracy_grid_scans.py \
  --input projects/lsst_y1/tests/data_vector/figures --prefix accuracy_grid_ \
  --output projects/lsst_y1/tests/data_vector/figures
```

## Limited N-random-models check in ΛCDM <a name="nmodels_check"></a>

The focused checks before this one, the native integration, the
non-Limber and the grid checks, each change one family of settings. This check
raises several numerical settings simultaneously, including the global
`accuracyboost`. That boost refines many grids and tables at once, so
the check tests any setting the focused checks did not cover. Its MCMC
and postprocessing settings inherit the selections of the focused checks.

The N-random-models check compares the MCMC settings against a reference,
in which several CAMB and CosmoLike settings 
are raised (Table 16), at several points.

The test reports failed points with their distances. Every
setting changes at once, so the check cannot tell which setting caused
a discrepancy. The section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost) separates
the non-integration part at one of the broad points.

The check is limited in two ways:

- The test runs only on 3×2pt with NLA;
- The test's reference keeps the non-Limber keys at their MCMC values,
  but its global `accuracyboost` of 3 still tightens the non-Limber
  calculation: it divides both early-exit tolerances by 5 and makes the
  non-Limber radial grid four times denser. The global boost changes
  many parts of the code at once; the section
  [The non-Limber checks in ΛCDM](#nonlimber_checks) studies the
  non-Limber settings one at a time and in more depth.
  
The CosmoLike core README explains the shared mechanism
in its section
"The N-random-models check".

**The settings it tests.** Table 16 lists the raised settings of the
reference; they change simultaneously.

<a name="accuracy_raised_settings"></a>

<!-- results: nmodels_settings -->
**Table 16.** The settings of the check: the MCMC values of the baseline
copies, the reference, and the finer reference, which raises only the
integration multipliers to show that the reference has converged. In
parentheses, the value the code uses after the global `accuracyboost`.
The bold rows name the check that selects each group of keys. The
CosmoLike core README, section "Accuracy checks", explains each setting.

| Setting | MCMC value | Reference | Finer reference |
| --- | --- | --- | --- |
| **[Native integration](#native_integration_accuracy)** |  |  |  |
| `integration_accuracy` (CosmoLike) | 0 | 10 | 10 |
| `integration_accuracy_ss`, `_gs`, `_gg` (CosmoLike) | 1 | 1 | 4 |
| **[Non-Limber checks](#nonlimber_checks)** |  |  |  |
| `lmax_nonlimber` (CosmoLike) | 225 | 225 | 225 |
| `nonlimber_tolerance_gg` (CosmoLike) | 0.001 | 0.001 (0.0002) | 0.001 (0.0002) |
| `nonlimber_tolerance_gs` (CosmoLike) | 0.0002 | 0.0002 (0.00004) | 0.0002 (0.00004) |
| `nonlimber_accuracyboost` (CosmoLike) | 1 | 1 (radial grid ×4) | 1 (radial grid ×4) |
| `nonlimber_zmax` (CosmoLike) | 4.5 | 4.5 | 4.5 |
| **[Grid checks](#grid_checks)** |  |  |  |
| `pk_z_refinement` (CosmoLike) | 1 | 1 | 1 |
| `pk_k_refinement` (CosmoLike) | 1 | 1 | 1 |
| `lensing_efficiency_refinement` (CosmoLike) | 1 | 1 | 1 |
| `fastpt_refinement` (CosmoLike) | 1 | 1 | 1 |
| `internal_accuracyboost` (CosmoLike) | 1 | 2 | 2 |
| **Global settings of this check** |  |  |  |
| `accuracyboost` (CosmoLike) | 1 | 3 | 3 |
| `lmax` (CosmoLike) | 50000 (shear); 65000 (3×2pt) | 200000 | 200000 |
| `kmax_boltzmann` (CosmoLike) | 5 | 40 | 40 |
| `AccuracyBoost` (CAMB) | 1.05 | 2 | 2 |
| `k_per_logint` (CAMB) | 10 | 50 | 50 |
| `kmax` (CAMB) | 10 | 50 | 50 |

### Cosmologies and nuisance parameters <a name="nmodels_draw"></a>

This test set of focused, held and broad points is shown in
Figure 7. The tables record each row's seed, and the tables' checksums are verified by the loader.
[50 broad and held inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

<img src="figures/nmodels_points.png" width="700" alt="LSST Y1: the 25 focused, 25 broad and 25 held points of the N-random-models check over the LCDM 3x2pt Fisher regions">

**Figure 7.** Points of the N-random-models check over the 68%
and 95% regions of the ΛCDM 3×2pt Fisher matrix of the focused draws,
in the cosmological parameters and the NLA alignment parameters
$`A_1^1`$ and $`A_1^2`$. Every broad and held point has
$`0.6 \le \sigma_8 \le 1`$ (the CAMB $`\sigma_8`$ of its point table); a point
outside that window would be drawn as a black cross. No $`\sigma_8`$ region is
shaded: $`\sigma_8`$ depends on more parameters than a panel shows.
Shaded: what the prior excludes inside the axis ranges.
[Generator](plot_nmodels_points.py)

### Results <a name="nmodels_results"></a>

Records are saved at
[All 75 distances](figures/accuracy_nmodels75_example2_seed137.txt) ·
[50-point record](figures/accuracy_nmodels_example2_seed137.txt) ·
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Reference focused vectors and precision](../frozen/nmodels_focused_example2.npz)

![Distances for 50 prior and 25 focused LSST Y1 3×2pt predictions](figures/accuracy_nmodels75_example2_seed137.png)

**Figure 8.** $`\Delta\chi^2`$ of the 3×2pt MCMC predictions at the
focused, broad and held points.
The bottom-right panel shows why broad points fail: the clustering
signal grows as $`A_s \big(b_1^{(i)}\big)^2`$ while the covariance stays at its fiducial
value, so a numerical error that is a fixed fraction of the signal gives
a $`\Delta\chi^2`$ that grows with the amplitude.

### Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings <a name="accuracy_cost"></a>

The native integration check (the section
[Finding the MCMC and postprocessing integration settings](#native_setting_scan))
already chose the post integration setting. What is left is the tuning of 
settings not related to CosmoLike integration. The check tests the following:
  
  - CosmoLike `accuracyboost`, `internal_accuracyboost`, `lmax` and `kmax_boltzmann`;
  - CAMB `AccuracyBoost`, `k_per_logint` and `kmax`.

This search finds which of them must be raised for postprocessing, and at what cost.

The N-random-models check finds broad points where the MCMC settings
fail. Scoring every candidate setting at all broad points is too expensive. 
This search therefore takes one point: the broad
point with the largest MCMC distance in the N-random-models record 
(`test_accuracy.py diagnose --cost-point largest`). 

The worst point is chosen when the search runs: the end-to-end script first
reruns the N-random-models check, then studies the broad point with the
largest $`\Delta\chi^2`$ in that new record, so the search always
follows the current worst point. A configuration that passes here is likely 
to pass at the milder broad points too; confirming that would mean scoring 
it at every broad point.

The search starts from the MCMC settings with the post
integration setting of the native integration check (the gray band of Figure 2,
read from its [selection record](figures/native_integration_selection.txt)).
The configurations:

- the MCMC settings, for comparison;
- the post integration setting alone;
- that setting with one of the settings above raised to its value in
  Table 16, one at a time (`accuracyboost` also at 1.5 and 2);
- that setting with all of them raised together;
- the reference.

Each timed configuration is evaluated twice, with five OpenMP threads (or
every core of a machine with fewer) and one BLAS thread. The first evaluation gives its
$`\Delta\chi^2`$ and also pays the one-time costs (the first CAMB
call, the CosmoLike tables). The second, at a different fixed point, 
is the timed one (to avoid caching). No $`\Delta\chi^2`$ is
computed at the timed point. One rank measures both the MCMC and
postprocessing integration settings. Other ranks take independent
configurations. The finer grid needs only the accuracy point unless
it becomes the timed reference. These times are reported only.

<!-- results: cost_search -->
**Table 17.** The configurations of the search and their Δχ² against
the two references of the search: the reference of Table 16 with
integration multipliers 4 instead of 1 (×4), and a finer one with
multipliers 8 (×8). The two time columns have different denominators
(the record names the machine and the rank layout):

- Full time: the wall time of one evaluation (CAMB + CosmoLike), as a
  percentage of the full time of the ×4 reference;
- CosmoLike time: the CosmoLike time of one evaluation, as a percentage
  of the CosmoLike time of the ×4 reference.

[Generator](cost_diagnostic_table.py).

| Configuration | Δχ² vs ×4 reference | Δχ² vs ×8 finer reference | Full time | CosmoLike time |
| --- | ---: | ---: | ---: | ---: |
| MCMC settings | 1.02 | 1.02 | 4% | 0% |
| post integration setting (PIS) | 0.082 | 0.082 | 4% | 0% |
| PIS + `accuracyboost=1.5` | 0.046 | 0.046 | 5% | 1% |
| PIS + `accuracyboost=2` | 0.045 | 0.045 | 5% | 1% |
| PIS + `accuracyboost=3` | 0.013 | 0.013 | 5% | 1% |
| PIS + `internal_accuracyboost=2` | 0.082 | 0.082 | 4% | 0% |
| PIS + `lmax=200000` | 0.083 | 0.083 | 4% | 0% |
| PIS + `kmax_boltzmann=40` | 0.084 | 0.084 | 6% | 0% |
| PIS + `AccuracyBoost=2` | 0.088 | 0.088 | 10% | 0% |
| PIS + `k_per_logint=50` | 0.082 | 0.082 | 7% | 0% |
| PIS + `kmax=50` | 0.084 | 0.084 | 6% | 0% |
| PIS + the other settings of the search raised | 8.0×10⁻³ | 8.0×10⁻³ | 47% | 2% |
| reference (all raised, level 10, ×4) | 0 | 3.6×10⁻⁸ | 100% | 100% |

**Results.**

Records are saved at
[Record](figures/accuracy_diagnostic/diagnostic.json) ·
[Theory vectors and precision](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz)

**How to read Table 17.** The rows give the post integration setting
alone, each other setting raised alone on top of it, and all of them
raised together. A row with $`\Delta\chi^2 < 0.2`$ removes the error at
this point, and its full-time column gives the price. The two time
columns are percentages of different reference times, so they cannot
be subtracted from each other.

### Running the N-random-models check <a name="nmodels_running"></a>

Before changing a setting of this check or regenerating its
references, read the appendix section
[FAQ: Where does the N-random-models check read its settings?](#nmodels_settings).

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
The postprocessing search at the end of this section measures times and
sets five threads in its own first step.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The checks
before the postprocessing search accept any thread count.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare predictions at the MCMC settings with the saved
vectors.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k nmodels
```

`COCOA_ACCURACY_NMODELS_FIGURES` sets the folder this step draws
Figure 8 into; unset, it goes to the system temporary folder.

**Refresh the saved vectors** (on purpose only). The commands evaluate
the saved points; they never draw new ones. These steps use the threads set at the start of this section.

**Step :one:**: Recompute and save the reference predictions.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels
```

**Step :two:**: Refresh the reference predictions for the 25 focused
inputs.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels-focused example2
```

**Redraw Figure 8** from its saved measurements.

**Step :one:**: Redraw Figure 8 without running CAMB or CosmoLike.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py \
  --plot-nmodels example2 --output /tmp/lsst_nmodels75.png
```

It reads the [75 scores](figures/accuracy_nmodels75_example2_seed137.txt),
the two point tables, the fiducial and the ΛCDM contours.

**Run the quick fiducial checks.** Seven pytest checks compare the
MCMC and raised settings at the fiducial, one at a time and all
together. They take minutes and catch a broken setting without the
75-point run. These steps use the threads set at the start of this
section.

**Step :one:**: Run the seven fiducial checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py \
    -k 'TestAccuracyAdvisory and not nmodels'
```

**Step :two:**: Test the accepted range of `integration_accuracy`,
without evaluating a cosmology.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

The output (excerpt):

```text
test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
  PASS integration_accuracy=-1: accepted
  PASS integration_accuracy=0: accepted
  PASS integration_accuracy=10: accepted
  PASS integration_accuracy=62: accepted
    ...
PASSED
============================== 1 passed in 0.70s ===============================
```

Every level in $`[-126,126]`$ must be accepted; $`\pm127`$ must stop
with `must be in [-126, 126]`. Each level runs in its own process, so a
crash for another reason fails the check.

**Run the postprocessing search** (the section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost)).

**Step :one:**: Set five OpenMP threads and one BLAS thread. The
diagnosis and its refinement measure times and refuse another count. On
a machine with fewer than five cores, set `OMP_NUM_THREADS` to the
number of cores.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Measure every configuration at the point of the rule,
against the reference of Table 16, into a new folder. To list the
configurations first, use `--dry-run` without `--output`.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest \
  --native-selection projects/lsst_y1/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/lsst_accuracy_cost_base
```

**Step :three:**: Rescore them against the search's reference
(integration multipliers 4), checked against its finer reference
(multipliers 8); only these two references are evaluated.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest --refine-from /tmp/lsst_accuracy_cost_base \
  --native-selection projects/lsst_y1/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/lsst_accuracy_cost_refined
```

For another model, run Steps :two: and :three: with `--config` (its CAMB
benchmark YAML), `--point` (every sampled parameter), `--timing-points`
(a header and one row) and `--native-selection`; start with
`--dry-run`. Check that its reference has converged: the ΛCDM
results here do not carry over.

**Step :four:**: Print the table of the search from its record, without
evaluating a model.

```bash
python projects/lsst_y1/tests/data_vector/cost_diagnostic_table.py
```

# Numerical accuracy in w0waCDM <a name="numerical_accuracy_w0wa"></a>

The checks of this group repeat two checks of the section
[Numerical accuracy in ΛCDM](#numerical_accuracy) with $`w_0`$ and
$`w_a`$ free. The w0wa Fisher region extends farther in $`\Omega_m`$
than the ΛCDM region, so settings that are accurate in ΛCDM need not
be accurate in w0waCDM.

1. Find the CosmoLike post settings (section
   [Native integration accuracy in w0waCDM](#cosmolike_postprocessing)).
2. Test the MCMC settings against a reference that raises several
   numerical settings simultaneously, `lmax_nonlimber` and early exits
   included
   (section [Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy)).

## Native integration accuracy in w0waCDM <a name="cosmolike_postprocessing"></a>

The native integration check in w0waCDM repeats the check of the
section [Native integration accuracy in ΛCDM](#native_integration_accuracy)
with $`w_0`$ and $`w_a`$ free, for cosmic shear and 3×2pt with NLA,
at the broad w0wa points. The focused points already pass at the
MCMC settings (the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy),
Table 20), so only the broad tail needs a post setting.

In w0waCDM the integration settings alone may not bring every broad
point to $`\Delta\chi^2 < 0.2`$. The scan therefore also raises the other
CosmoLike settings: `accuracyboost`, `internal_accuracyboost`, `lmax`
and, for 3×2pt, `lmax_nonlimber`.

CAMB keeps the MCMC settings of the w0wa example in the candidates and
in the reference. The candidates also request the same k range from
CAMB: the product `kmax_boltzmann` × `accuracyboost` stays equal. A
difference between two candidates therefore comes from CosmoLike alone.

The reference raises these settings (the last two keys only for 3×2pt):

    integration_accuracy: 7
    integration_accuracy_ss: 2
    integration_accuracy_gs: 2
    integration_accuracy_gg: 2
    accuracyboost: 3
    internal_accuracyboost: 2
    lmax: 200000
    lmax_nonlimber: 800
    nonlimber_tolerance_gg, nonlimber_tolerance_gs: 0 (both early exits off)

The finer reference raises the three multipliers to 4. The records of
Table 18 give the distance between the two references, which must stay
far below $`\Delta\chi^2 = 0.2`$ for the reference to count as converged.

<!-- results: native_w0wa -->
**Table 18.** The largest Δχ² at the broad w0wa points, with the number
of points at or above 0.2 in parentheses. An integration setting is
written as the four values (`integration_accuracy`,
`integration_accuracy_ss`, `integration_accuracy_gs`,
`integration_accuracy_gg`). Settings a row does not name
stay at their MCMC values, except that a row raising `lmax_nonlimber`
turns both early exits off.
[Shear record](w0wa_accuracy/shear/cosmolike_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)

| Settings (CAMB at the MCMC settings) | Cosmic shear, NLA | 3×2pt, NLA |
| --- | ---: | ---: |
| MCMC settings, integration (0, 1, 1, 1) | 0.84 (3) | 5.66 (11) |
| Integration only, the grid row with the smallest largest Δχ² (shear (7, 1, 1, 1); 3×2pt (6, 1, 1, 1)) | 0.24 (1) | 0.47 (3) |
| `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000, at integration (0, 1, 1, 1) | 0.71 (2) | 5.30 (9) |
| Selected: `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and integration (0, 4, 1, 1); for 3×2pt also `lmax_nonlimber` at 400 with both early exits off | 4.5×10⁻³ (0) | 8.9×10⁻³ (0) |

### Cosmologies and nuisance parameters <a name="native_w0wa_points"></a>

The w0waCDM checks use the points of the w0wa examples, drawn inside
the exact priors of `mcmc/EXAMPLE_MCMC4.yaml` (the 3×2pt w0wa MCMC
example), with $`w_0`$ and $`w_a`$ varying with the point (Figure 9):

- **Focused points** of each probe, from that probe's w0wa Fisher
  matrix. Each Fisher matrix was computed with CAMB and HMCode2020
  at the ΛCDM fiducial
  $`(\Omega_m, 10^9A_s, w_0, w_a) = (0.3, 2.1, -1, 0)`$; its derivative
  steps passed the convergence check.
  Cosmic shear: [Fisher reference](../fisher_reference/mcmc_w0wa/shear/reference.json) ·
  [Coordinates](../fisher_reference/mcmc_w0wa/shear/focused_25_joint.txt).
  3×2pt: [Fisher reference](../fisher_reference/mcmc_w0wa/3x2pt/reference.json) ·
  [Coordinates](../fisher_reference/mcmc_w0wa/3x2pt/focused_25_joint.txt)
- **Broad points** of each probe, drawn from the prior.
  [Cosmic shear coordinates](../fisher_reference/mcmc_w0wa/shear/prior_25.txt) ·
  [3×2pt coordinates](../fisher_reference/mcmc_w0wa/3x2pt/prior_25.txt)

The native integration check in w0waCDM scores its candidates at the
broad points; the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy) uses
both sets.

<img src="figures/test_points_w0wa.png" width="900" alt="LSST Y1: focused and broad test points of the w0waCDM checks over the w0wa Fisher regions, cosmic shear below and 3x2pt above the diagonal">

**Figure 9.** The focused and broad points of the
w0waCDM checks over the 68% and 95% regions of each probe's w0wa Fisher
forecast: cosmic shear in the lower triangle, 3×2pt in the upper
triangle. Shaded: what the prior excludes inside the axis ranges.
[Generator](plot_test_points.py)

### Finding the postprocessing CosmoLike settings in w0waCDM <a name="native_w0wa_scan"></a>

The scan walks its candidates in this fixed order:

1. the integration grid of the section
   [Finding the MCMC and postprocessing integration settings](#native_setting_scan);
2. one CosmoLike setting raised at a time, in this order:

       accuracyboost: 2
       accuracyboost: 3
       internal_accuracyboost: 2
       lmax: 200000

3. `accuracyboost: 3`, `internal_accuracyboost: 2` and `lmax: 200000`
   together, first at the MCMC integration (0, 1, 1, 1), then with each
   integration setting of the grid;
4. for 3×2pt, `lmax_nonlimber: 400`, `600` and `800`, each with both
   early exits off, at the MCMC settings otherwise;
5. for 3×2pt, each of these `lmax_nonlimber` values, with both early
   exits off, together with the three settings of candidate 3 and each
   integration setting of the grid.

The candidates that do not raise `lmax_nonlimber` keep its MCMC value
and the MCMC early exits. A candidate is eligible only when it is at least as
strict, key by key, as both the MCMC setting and the ΛCDM
postprocessing setting of Table 1. The scan compares `kmax_boltzmann`
as `kmax_boltzmann` × `accuracyboost`, the k range a candidate requests
from CAMB.

For each probe the scan selects among the eligible candidates with the
postprocessing rule of the [Overview](#the_tests). If no eligible
candidate passes, it keeps the eligible candidate with the lowest
maximum $`\Delta\chi^2`$ (ties: the smaller median, then the earlier
candidate) and prints a warning.

**How to read Table 18.** Each row raises one family of settings, or
several together, and gives the largest broad-point Δχ² with the
number of points at or above 0.2. The selected row is the first
candidate of the scan order that is eligible and stays below
$`\Delta\chi^2 = 0.2`$ at every broad point. Eligible means at least as
strict, key by key, as both the MCMC setting and the ΛCDM
postprocessing setting of Table 1.

The integration-only row and the row that raises `accuracyboost`,
`internal_accuracyboost` and `lmax` alone show which settings carry the
broad tail; the records of Table 18 hold every candidate. The selected
row gives the CosmoLike post settings of Table 1. Table 1 takes its
CAMB settings from the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy).

### Running the native integration check in w0waCDM <a name="cosmolike_postprocessing_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set five OpenMP threads and one BLAS thread. The scan
measures times. It accepts any thread count per MPI process; five, or
every core of a machine with fewer, keeps its times comparable between
runs. The blocks also set `NUMEXPR_NUM_THREADS=1`, which this scan
requires.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Score the integration candidates and the raised
CosmoLike settings at the broad points, for cosmic shear and then for
3×2pt.

Cosmic shear:

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --mpi
```

</details>

3×2pt:

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe 3x2pt --cosmolike-postprocessing --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe 3x2pt --cosmolike-postprocessing --mpi
```

</details>

In an end-to-end run, set `w0wa_cosmolike_post_shear` (or
`w0wa_cosmolike_post_3x2pt`) to 0 in `DIR/progress.txt`; then
`--resume DIR` makes [run_end_to_end.sh](run_end_to_end.sh) run this scan
again in the run folder `DIR`.

**Step :three:**: (optional) Apply the selection rule again to the
distances of the stored records, without evaluating a model.

Cosmic shear:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --reselect
```

3×2pt:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe 3x2pt --cosmolike-postprocessing --reselect
```

The command rewrites the records of Table 18 with the new choice. It
refuses a record of another scan, for example other broad points,
other candidates or other references; that scan needs Step :two: again.

**Step :four:**: (optional) Draw one figure per probe from the saved
records, without evaluating a model: a $`\Delta\chi^2`$ panel and a
time panel for every row of the scan, with the selected row marked.
Run one of these alternatives.

Into `projects/lsst_y1/chains/plot_cosmolike_postprocessing/`:

```bash
python projects/lsst_y1/tests/data_vector/plot_cosmolike_postprocessing.py
```

The published figures (developers),
[cosmolike_postprocessing_shear.png](w0wa_accuracy/cosmolike_postprocessing_shear.png) and
[cosmolike_postprocessing_3x2pt.png](w0wa_accuracy/cosmolike_postprocessing_3x2pt.png),
into their folder:

```bash
python projects/lsst_y1/tests/data_vector/plot_cosmolike_postprocessing.py \
  --output projects/lsst_y1/tests/data_vector/w0wa_accuracy
```

## Limited N-random-models check in w0waCDM <a name="lcdm_w0wa_accuracy"></a>

This check compares the MCMC prediction in w0waCDM with a reference
that raises several numerical settings simultaneously (Table 19),
`lmax_nonlimber` and the early exits included. The check is limited in two ways:

- it runs only on cosmic shear and 3×2pt with NLA;
- `nonlimber_accuracyboost` stays at its MCMC value, although the
  global `accuracyboost` of the last candidate and the reference also
  refines the non-Limber radial grid; the section
  [Radial grid density](#nonlimber_density) tests that grid alone in ΛCDM.

**The settings it tests.** The check starts from the ΛCDM numerical
setting, the numerical settings of the baseline copy of the ΛCDM
example, with $`w_0`$ and $`w_a`$ free. The ΛCDM postprocessing setting
keeps the global `accuracyboost` at 1, and with it `lmax_nonlimber`,
the CosmoLike k range, the CAMB accuracy and the other CosmoLike boosts
at their MCMC values, with the non-Limber early exits on. A w0waCDM cosmology changes the expansion history and the
growth of structure, so the check raises these settings again. Each
candidate of the ladder adds one family of settings to the candidate
before it (Table 19):

1. non-Limber early exits off: galaxy clustering and galaxy–galaxy
   lensing use the exact (non-Limber) projection at low multipoles. By
   default it hands over to the Limber approximation as soon as the two
   agree within a tolerance; this candidate removes that early
   hand-over, so the exact projection runs up to its largest multipole;
2. non-Limber $`\ell_{\max}`$ (`lmax_nonlimber`): raises that largest multipole, so the exact
   projection covers more multipoles before the Limber approximation
   takes over;
3. CAMB accuracy: CAMB computes the matter power spectrum with a higher
   internal accuracy, more wavenumber samples and a larger maximum
   wavenumber;
4. all raised: CosmoLike also raises its accuracy boosts
   (`accuracyboost`, `internal_accuracyboost`), which refine many of its
   grids and tables at once, and its integration level, for more nodes
   in the radial integrals. It also raises `lmax`, the largest multipole
   of the sums that turn angular power spectra into correlation
   functions, and `kmax_boltzmann`, the k range it asks of CAMB.

The order is fixed in the code. Each candidate adds settings to the
one before, so a later candidate is at least as strict as an earlier
one and usually slower. The order of the families follows their
expected cost for this survey; it is not a measured ranking. The first
candidate that passes is therefore the least strict passing candidate
of this ladder, not necessarily the cheapest setting that would pass.

Every candidate is scored against the reference, which raises the
integration multipliers, `kmax_boltzmann` and the CAMB accuracy once
more. The records of Table 20 give the distance of the last candidate
from the reference at the focused points. It must stay far below
$`\Delta\chi^2 = 0.2`$ for the reference to count as converged.

<!-- results: w0wa_scan_settings -->
**Table 19.** Settings of the w0wa scan: the ΛCDM numerical setting,
the candidates of the ladder in order, and the reference. Where `lmax` has
two values, the first is for cosmic shear and the second for 3×2pt.
The records name the columns `base`, `zero_early_exit`, `cap400`,
`camb2`, `high` and `finer`.

| Key | ΛCDM setting | Non-Limber early exits off | Non-Limber $`\ell_{\max}`$ | CAMB accuracy | All raised | Reference |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Integration** |  |  |  |  |  |  |
| `integration_accuracy` | 0 | 0 | 0 | 0 | 10 | 10 |
| `integration_accuracy_ss` | 1 | 1 | 1 | 1 | 1 | 2 |
| **CAMB, k range, `lmax` and boosts** |  |  |  |  |  |  |
| `accuracyboost` | 1 | 1 | 1 | 1 | 3 | 3 |
| `internal_accuracyboost` | 1 | 1 | 1 | 1 | 2 | 2 |
| `kmax_boltzmann` | 5 | 5 | 5 | 5 | 40 | 60 |
| `lmax` | 50000 / 65000 | 50000 / 65000 | 50000 / 65000 | 50000 / 65000 | 200000 | 200000 |
| CAMB `AccuracyBoost` | 1.05 | 1.05 | 1.05 | 2 | 2 | 3 |
| CAMB `k_per_logint` | 10 | 10 | 10 | 50 | 50 | 70 |
| CAMB `kmax` | 10 | 10 | 10 | 50 | 50 | 70 |
| **3×2pt only** |  |  |  |  |  |  |
| `integration_accuracy_gs` | 1 | 1 | 1 | 1 | 1 | 2 |
| `integration_accuracy_gg` | 1 | 1 | 1 | 1 | 1 | 2 |
| `lmax_nonlimber` | 225 | 225 | 400 | 400 | 400 | 400 |
| `nonlimber_tolerance_gg` | 0.001 | 0 | 0 | 0 | 0 | 0 |
| `nonlimber_tolerance_gs` | 0.0002 | 0 | 0 | 0 | 0 | 0 |

### Cosmologies and nuisance parameters <a name="lcdm_w0wa_points"></a>

The check uses the focused and broad points of the section
[Cosmologies and nuisance parameters](#native_w0wa_points) of the
native integration check in w0waCDM (Figure 9). Figure 10 compares the
focused points of ΛCDM and w0waCDM.
[Plotted coordinates](figures/lcdm_w0wa_space_focused_points.npz)

![LSST Y1 ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

**Figure 10.** The ΛCDM and w0wa focused points over each model's
Fisher ellipses. Gray: the prior ranges $`-2<w_0\leq-0.01`$ and
$`-3\leq w_0+w_a<-0.4`$.

### Results <a name="lcdm_w0wa_results"></a>

For both probes the ΛCDM numerical setting passes at every focused
point, so it stays the MCMC setting in w0waCDM (Table 20).

<!-- results: w0wa_selected -->
**Table 20.** The selected w0wa MCMC settings at the focused and broad
points; in parentheses, the number of broad points at or above 0.2.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 9.1×10⁻³ | 0.85 (3) |
| 3×2pt | the ΛCDM numerical setting | 0.016 | 5.09 (11) |

The scan also allows an **affordable upgrade**. A stricter candidate
replaces the ΛCDM setting when both conditions hold:

- it adds less than 10%, or less than 0.01 s, per evaluation in both
  CosmoLike and CAMB time (on paired points);
- it lowers the median $`\Delta\chi^2`$ of the focused or the broad rows
  by at least 0.1.

Table 20 names the selected setting of each probe, an
upgrade when one qualified; the records give the cost and median of
every candidate. The timings cover CosmoLike and CAMB, not the whole
Cobaya step.

The last candidate of Table 19 (all raised) is the source of the CAMB
keys and `kmax_boltzmann` of the post setting in Table 1. It must bring
the broad points of both probes far below $`\Delta\chi^2 = 0.2`$; the
score records below give the values, and for 3×2pt the squares of
Figure 11 show them.

Raising the other settings together with the integration closes the
broad tail that integration alone leaves open (the section
[Native integration accuracy in w0waCDM](#cosmolike_postprocessing)).
[Shear scores](w0wa_accuracy/shear/results.json) ·
[Shear ΛCDM-setting broad scores](w0wa_accuracy/shear/base_broad_results.json) ·
[3×2pt scores](w0wa_accuracy/3x2pt/results.json) ·
[3×2pt ΛCDM-setting broad scores](w0wa_accuracy/3x2pt/base_broad_results.json)

![LSST Y1 ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

**Figure 11.** Distances of the ΛCDM and w0wa MCMC predictions from the
reference of Table 19 at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the last candidate of Table 19 (all raised).

### Running the limited N-random-models check in w0waCDM <a name="lcdm_w0wa_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set five OpenMP threads and one BLAS thread. The
paired-time step measures times, so it uses five threads, or every core
of a machine with fewer (set `OMP_NUM_THREADS` to that count). The
thread comparison needs at least two threads. The blocks also set
`NUMEXPR_NUM_THREADS=1`, which this check requires.

- Linux

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

The Fisher points are committed inputs. The end-to-end run times cosmic
shear and 3×2pt together. For each point, the same MPI rank measures the baseline
and the stricter candidates at both w0wa and the corresponding ΛCDM
coordinates. The scoring ranks share the ordered measurements from this run.

**Step :two:**: Redraw Figure 10 from the saved points. Run one of these
alternatives.

Into `projects/lsst_y1/chains/plot_lcdm_w0wa_space/`:

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_space.py
```

The published Figure 10 (developers):

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_space.py \
  --output projects/lsst_y1/tests/data_vector/figures/lcdm_w0wa_space.png
```

Steps :three: to :six: run once with `--probe shear` and once with
`--probe 3x2pt`.

**Step :three:**: Check the settings and the determinism of repeated
evaluations.

The thread check keeps the allocated OpenMP team for CAMB. CosmoLike
warms up at the first focused point, evaluates it twice, visits a second point and
returns to the first. CAMB reuses its predictions at repeated points,
while CosmoLike runs again on each visit. A separately initialized model
evaluates the first point with one CosmoLike thread. The predictions
must agree bit for bit.

Cosmic shear:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --preflight
```

3×2pt:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --preflight
```

**Step :four:**: Measure the paired times. After a warm-up, `--retime`
measures CosmoLike and CAMB separately at ten changing w0wa points and
at their ΛCDM counterparts. Each rank warms up each model before it
times its assigned points. The timing measurements run CAMB and
CosmoLike afresh at each point.

Cosmic shear:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --retime
```

3×2pt:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --retime
```

**Step :five:**: Score the candidates at the focused and broad points.

Cosmic shear:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --run
```

3×2pt:

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --run
```

**Step :six:**: Score the ΛCDM setting at the same broad points.

Cosmic shear:

```bash
python projects/lsst_y1/tests/data_vector/score_w0wa_broad_baseline.py --probe shear --install
```

3×2pt:

```bash
python projects/lsst_y1/tests/data_vector/score_w0wa_broad_baseline.py --probe 3x2pt --install
```

`--install` writes the scorer's record beside `results.json`; without
it, the record goes to `projects/lsst_y1/chains/w0wa_accuracy/<probe>/`.

**Step :seven:**: Draw Figure 11 from the saved records. Run one of these
alternatives.

Into `projects/lsst_y1/chains/plot_lcdm_w0wa_accuracy/`:

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_accuracy.py
```

The published Figure 11 (developers):

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_accuracy.py \
  --output projects/lsst_y1/tests/data_vector/w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png
```

To plot a run in another folder, pass its `results.json` to
`--w0wa-record` and give `--output`. The baseline broad scorer accepts
the same `--output`.

**Where the paired times go** <a name="w0wa_timing_refresh"></a>

The end-to-end run keeps `w0wa_timings/<probe>/timing.json` in its run
folder for scoring and resume. It writes the temporary vectors to
`w0wa_accuracy/<probe>/` in that same folder. Standalone commands use
`projects/lsst_y1/chains/w0wa_accuracy/<probe>/timing.json` by default.
If you set `--work`, use the same folder for timing and scoring. These
measurements stay out of Git. Publication keeps the scientific results.

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions (Table 22). The test requires every
[focused point](#the_tests) to keep that distance below 0.2 for both
probes; the broad points are reported with their distances.

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at the broad and focused
points of each probe. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. The selected
likelihoods use the total matter power. Differences come from the
emulated physics, the wavenumber range and the extrapolation beyond
it.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits of Table 21 and the emulator support cuts (the
parameter range in which the emulators were trained). Saved points and
plots keep the ranges recorded when they were made.

**Table 21.** Analysis limits of the comparison points, with the EMUL2
bounds on the dark-energy parameters.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2; EMUL2 bound w₀ ≥ −1.35 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4; EMUL2 bound w₀ + wₐ ≤ −0.7 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The two saved benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), also
include the support bounds of the EMUL2 examples. The test adds them to
the same box of allowed values, so the Fisher matrix, its bounded
samples, the contours and the focused points stay inside the emulator
range:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The other sampled parameters
keep the project priors. The test refuses a supplied point table with a
row outside the box, bounds included.

The test lists rows outside the other EMUL2 support cuts, or with CAMB
$`\sigma_8`$ outside $`[0.6, 1.0]`$, as unscored. A supplied row keeps
its coordinates and status. Users can check new draws for a calibration
against these limits before they save the sample.

## Saved comparison figures <a name="emulator_figures"></a>

Both benchmarks use the MCMC settings of the examples (the section
[Summary of recommended settings](#recommended_settings)), with the
early-exit tolerances of each example. Every pair of predictions was
finite and inside the support cuts.

<!-- results: emul2_distances -->
**Table 22.** Distance between the EMUL2 and CAMB predictions at the
same MCMC settings.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.19 | 7.53 | 13 | 21 |
| Shear, focused | 0.018 | 0.092 | 25 | 25 |
| 3×2pt, broad | 0.61 | 3.78 | 3 | 15 |
| 3×2pt, focused | 0.080 | 0.15 | 25 | 25 |

[Cosmic shear, broad](figures/e5_shear/summary.txt) ·
[Cosmic shear, focused](figures/e5_shear/local/summary.txt) ·
[3×2pt, broad](figures/e5_3x2pt/summary.txt) ·
[3×2pt, focused](figures/e5_3x2pt/local/summary.txt)

![LSST Y1 cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Figure 12.** Distances between the EMUL2 and CAMB cosmic-shear
predictions at the broad and focused points. The Fisher contours
marginalize the nuisance parameters.

![LSST Y1 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

**Figure 13.** Distances between the EMUL2 and CAMB full 3×2pt
predictions at the broad and focused points. The Fisher contours
marginalize the nuisance parameters.

<!-- end hybrid-emulator figure -->

## Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The pytest version of the comparison lives in `test_emul2.py`; the
file and folder names and the `--kind e5` option still use the short
name `e5` for this test. It reads the saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, the
comparison, the FoM screen (the section
[FoM convergence](#fom-convergence)) and the regeneration (the section
[Regenerating the saved Fisher calibration](#fisher_reference_regeneration))
refuse a benchmark whose CAMB block is different. The comparison also
refuses a saved Fisher calibration, or a focused table taken from one,
if its recorded physics is different or missing. The error message names the file, each difference and the
regeneration command.

The [shear](../fisher_reference/calibration_provenance.json) and
[3×2pt](../fisher_reference/3x2pt/calibration_provenance.json) records
identify the source YAML by its checksum and check its effective prior
bounds against the installed benchmark.

The shear calibration uses 705 data rows that pass the mask and 19
parameters with derivatives. The full 3×2pt calibration uses 959 rows
and 29 parameters. Each uses its own precision matrix and nuisance
priors. For clustering, the bounded Fisher samples also apply the
amplitude–bias cut of the 3×2pt example (the [Overview](#the_tests)).
The NLA calibration fixes the TATT-only coefficients $`A_2^1`$,
$`A_2^2`$ and $`b_{\rm TA}`$ (`LSST_A2_1`, `LSST_A2_2`, `LSST_BTA_1`).

The [shear
record](../fisher_reference/joint_points.json) and [3×2pt
record](../fisher_reference/3x2pt/joint_points.json) identify where
each point came from. In
advisory mode, the comparison still needs CAMB predictions and at least
one valid pair. It saves both vectors and reports the points above the threshold
($`\Delta\chi^2 = 1`$ by default).

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).
By default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
comparison measures no times.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Before a comparison, run the YAML, provider and
point-table checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_emul2.py \
  -k 'TestEmul2YamlsUseOnlyEmulators or test_emul2_runtime_providers or TestBenchmarkTables'
```

The output (excerpt):

```text
test_emul2.py::TestEmul2YamlsUseOnlyEmulators::test_numbered_emul2_theory_uses_only_emulators
PASSED
...
================ 9 passed, 5 deselected, 32 warnings in 19.20s =================
```

The runtime check prints each YAML, the Cobaya theory block that
provides each quantity, a positive $`\sigma_8(0)`$ and the OpenMP
thread counts. Both evaluations must use the configured threads. A
provider failure names the theory connection to inspect; a table
failure names an invalid coordinate or sample count.

**Step :three:**: Run one of these alternatives.

- Pytest

      python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/lsst_y1/tests/compare_emulator_camb.py --advisory \
        --output projects/lsst_y1/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/lsst_y1/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/compare_emulator_camb.py --mpi --advisory

The options of the driver do the following:

- `--probe 3x2pt`: run the full 3×2pt comparison. In the serial
  command, also change the output directory from `emulator_check/shear`
  to `emulator_check/3x2pt`.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 1`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.

The comparison plot shows the saved 68% and 95% bounded Fisher
contours, with the nuisance parameters marginalized. The saved Fisher
calibration records the Fisher matrix, priors, fiducial and data
selection.

- `--fisher-reference`: select another saved Fisher calibration
  directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:**: Redraw the serial run of
[Running the comparison](#emulator_running) from its saved points,
distances and contours. After an end-to-end run, the comparison folders
are `projects/lsst_y1/chains/data_vector_tests/JOB_ID/e5_shear` and
`e5_3x2pt` instead.

```bash
python projects/lsst_y1/tests/compare_emulator_camb.py --plot-only projects/lsst_y1/chains/emulator_check/shear
```

### Regenerating the saved Fisher calibration <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark. It runs the quick FoM screen of the section
[FoM convergence](#fom-convergence)
and draws bounded Fisher samples. It writes `prior_25_joint.txt` and
`focused_25_joint.txt` tables, with
every coordinate named, to the output directory. The point tables in
the repository keep the selection recorded in each probe's
`joint_points.json`; the hybrid-emulator comparison reads these rows
directly.

`reference.json` records the physics of the run and how the run drew
both tables. The calibration does not accept `--ladder`, the
`check_fom_convergence.py` option that selects a named accuracy ladder
for the quick screen.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
calibration measures no times; set the count per MPI rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compute a candidate reference for one probe. The
commands show cosmic shear; for 3×2pt, write `--probe 3x2pt` and end
the output folder with `3x2pt` instead of `shear`.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/lsst_y1/chains/fisher_reference_candidate/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/lsst_y1/chains/fisher_reference_candidate/shear

The run writes the candidate to `reference/` inside the output folder.
It does not change `tests/fisher_reference/`. The end-to-end run does not
run this calibration; with `--with-fisher` it recomputes the
Fisher-focused region with `tests/fisher_region.py compute`.

**Step :three:**: Before installing the contour files, check the candidate
calibration against the physics, data selection and priors of the
probe. Keep the saved joint comparison points and their provenance
records as they are.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number
([What the FoM measures](#fom_definition)).

A derivative subtracts nearby predictions, so it amplifies their
numerical noise: numerical steps that the likelihood tolerates can
still bias a derivative. The MCMC settings are therefore never used for
derivatives, and the Fisher settings are selected separately. The
Fisher setting is the first setting of the ladder above the MCMC
settings for which every more accurate setting changes every estimated
FoM by less than 1%.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 24. The ladder of Table 24
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 23 compares the bold row
with the examples.

<!-- results: fisher_controls -->
**Table 23.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0.0001, 0.0001 | off (0, 0) |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together (Table 23). It
also turns the non-Limber early exit off for every derivative: a switch
multipole that moves with the parameters puts steps into the
finite-difference derivatives
(the section
[The non-Limber to Limber transition](#nonlimber_projection)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every row of the ladder keeps these
settings:

    lmax_nonlimber: 225
    integration_accuracy_ss: 1
    integration_accuracy_gs: 1
    integration_accuracy_gg: 1
    lmax: 50000 (cosmic shear), 65000 (3×2pt)
    kmax_boltzmann: 5 (Mpc⁻¹)
    CAMB kmax: 10 (Mpc⁻¹, the maximum transfer wavenumber)

The likelihood requests the matter power up to `accuracyboost` ×
`kmax_boltzmann`, and the larger of this request and the CAMB `kmax`
wins. The effective limits are therefore 10, 10, 15 and 20 Mpc⁻¹ in the
rows of Table 24.
[FoM driver](../check_fom_convergence.py) · the section
[The non-Limber to Limber transition](#nonlimber_projection)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks the three FoM targets of Table 25 separately (the
section [What the FoM measures](#fom_definition)).

<!-- results: fom_ladder -->
**Table 24.** The FoM ladder. The bold row is the Fisher setting, the
`# selected Fisher setting` line of each probe's record. The
CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three targets.
[Cosmic shear record](../fisher_reference/forecast_shear/fisher/fom_accuracy.tsv) ·
[3×2pt record](../fisher_reference/forecast_3x2pt/fisher/fom_accuracy.tsv)

| CosmoLike `accuracyboost` | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **4** | **2/50** | **8.8×10⁻³%** | **0.045%** |
| 3 | 5 | 3/75 | 3.2×10⁻³% | 3.6×10⁻³% |
| 4 | 6 | 4/100 | 4.6×10⁻⁴% | 2.1×10⁻⁴% |

By the selection rule, every row after the bold one changes every
estimated FoM by less than 1%, for both probes. A column here is the derivative of the data vector with respect to
one parameter. The shear check refines seven of its 14 numerical
columns and computes five extra shear-calibration columns analytically.
The 3×2pt check refines five of its 29 numerical columns. The check
does not constrain smooth shifts of the derivatives or the noise in the
columns it does not refine.

At the selected settings, a comparison evaluated the notebook and
likelihood predictions at five $`\Omega_{\rm m}`$ values spaced by
0.0075. The comparison subtracted the central prediction of each
implementation. For both probes the two implementations returned the
same stencils. Both
notebook wrappers restored the MCMC level-0 predictions bit for bit.

The forecast samples $`(w_0,w_0+w_a)`$, and the notebooks use
$`(w_0,w_a)`$; the derivative stencils point in different directions
in the two coordinate systems (the section
[What the FoM measures](#fom_definition)).

## What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det S_{\mathrm{pair}}}`$. Here $`S_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix $`S = F^{-1}`$ for that
pair, with nuisance parameters marginalized in the Gaussian
approximation. Each
run reports the three targets of Table 25 from the same Fisher matrix.

**Table 25.** The three FoM targets.

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix. The
contour calibration of the hybrid-emulator comparison uses its own
fiducial, $`w_0=-0.9`$, $`w_a=0`$, and reports only the first two
targets.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings with a five-point stencil: the predicted data vectors
$`d_{-2}, d_{-1}, d_0, d_{+1}, d_{+2}`$ at the parameter values
$`\theta_0 + n\,\epsilon`$, $`n = -2, \dots, 2`$, with $`\theta_0`$ the
fiducial value and $`\epsilon`$ the step. The derivative is

```math
\frac{\partial d}{\partial\theta} \simeq \frac{d_{-2} - 8\,d_{-1} + 8\,d_{+1} - d_{+2}}{12\,\epsilon} .
```

To estimate the numerical noise, the test takes the fourth difference
of the same five predictions,

```math
\Delta^4 d = d_{+2} - 4\,d_{+1} + 6\,d_0 - 4\,d_{-1} + d_{-2} .
```

For a smooth prediction the fourth difference scales as $`\epsilon^4`$,
so halving the step divides it by $`2^4 = 16`$; at a small step, what
remains is mostly numerical noise. If each prediction carries
independent noise of the same size $`\sigma`$, the fourth difference
carries $`\sqrt{1^2+4^2+6^2+4^2+1^2} = \sqrt{70}`$ times that noise. The
test therefore estimates the noise of one prediction as

```math
\sigma = \sqrt{\frac{(\Delta^4 d)^{\mathsf T}\,C^{-1}\,\Delta^4 d}{70}} ,
```

with $`C`$ the data covariance: the covariance-weighted norm of the
fourth difference divided by $`\sqrt{70}`$. The noise of the derivative
follows as $`a = \tfrac{130}{144}\,(\sigma/\epsilon)^2`$, where
$`130/144`$ is the sum of the squared stencil weights
$`(1, -8, 8, -1)/12`$.

By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. Both
benchmarks use an absolute step of $`2\times10^{-4}`$ for the photo-z
shift of source bin 5, `LSST_DZ_S5`. All steps fit inside the priors.

## Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the
derivatives of the predicted data vector with respect to all
cosmological and nuisance parameters. With data covariance $`C`$ and
Gaussian-prior precision $`P`$, the baseline calculation gives
$`F_0=D^{\mathrm{T}}C^{-1}D+P`$, $`S=F_0^{-1}`$ and
$`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$ labels the two
parameters of the target pair (for the CPL target, $`w_0`$ and $`w_a`$).
Taking its 2×2 block from the **full inverse** $`S`$ includes the
marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$. Here
$`j`$ runs over all sampled parameters, $`e_j`$ is the numerical error of
the derivative with respect to parameter $`j`$, and
$`\langle\cdot\rangle`$ is the average over noise realizations (the
section [What the FoM measures](#fom_definition) gives the estimate
from the fourth difference).

To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the target pair. The factor $`\frac{1}{2}`$ comes from the
square root in the FoM.

Noise therefore matters most in the derivatives with large weights
$`R_j^2\sigma_j^2`$. The test refines only those selected
derivatives at each higher setting.

The estimate assumes that the derivative errors have zero mean and are
uncorrelated. At each setting $`q`$, it adds the noise estimates of the
selected columns, weighted by the inverse covariance, to the diagonal
of the full baseline Fisher matrix:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`\mathrm{diag}(a_q)`$ is the diagonal matrix that holds the noise
estimate $`a_j`$ at setting $`q`$ for each selected column $`j`$ and zero
for the other columns.

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. The numerator uses the noise estimates at the refined
settings; the denominator uses the same columns at the baseline
settings. Only the baseline needs all derivatives. A small change of
the ratio shows convergence within the noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

**Selecting the Fisher accuracy.** Table 24 compares consecutive rows.
For selection, let $`\rho_t(q)`$ be the estimated FoM ratio above for
the target pair $`t`$ at the ladder setting $`q`$. Choose the first
setting $`q`$ above the baseline that satisfies

```math
\max_{t,\,q'>q}\left|\frac{\rho_t(q')}{\rho_t(q)}-1\right| < 0.01.
```

The maximum includes the applicable target pairs $`t`$ and all stricter
settings $`q'`$. The last row cannot confirm itself, so it cannot be selected.

## Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost (`nonlimber_accuracyboost`) stays fixed. The targets
and fiducials are those of the section
[What the FoM measures](#fom_definition).

## Non-Limber early exits inside a derivative stencil <a name="fom_stencil"></a>

The non-Limber early exit (the section
[The non-Limber to Limber transition](#nonlimber_projection)) can
move by one block of multipoles between two nearby parameter values. A
Fisher derivative then picks up a step that is not physics.

The test uses the
[3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml), with
$`w(a)=w_0+w_a(1-a)`$ around $`w_0=-0.9`$, $`w_a=0`$. It evaluates a
five-point stencil in $`w_0`$, $`w_a`$ and the linear bias $`b_1^{(5)}`$ of
the highest lens bin, and takes the fourth difference of the
predictions; an early-exit switch inside the stencil shows up there.
The test passes when:

- the noise estimate $`\sigma`$ of the section
  [What the FoM measures](#fom_definition), the covariance-weighted
  norm of the fourth difference divided by $`\sqrt{70}`$, stays below
  0.002;
- rank-five SVD stays within 15% (plus $`10^{-6}`$) of FKEM at the same
  $`\ell_{\max,\rm NL}`$.

<!-- results: stencil_exits -->
**Table 26.** Stencil check: fourth-difference norm divided by
$`\sqrt{70}`$, level 0, both exits off (bound 0.002). $`\ell_{\max}`$ in
the rows is `lmax_nonlimber`; $`b_5`$ is the linear bias of lens bin 5
(`LSST_B1_5`).
[Record](figures/nonlimber_stencil_level0.json)

| Engine, $`\ell_{\max}`$ | $`w_0`$ | $`w_a`$ | $`b_5`$ |
| --- | ---: | ---: | ---: |
| FKEM, 225 | 6.0×10⁻⁴ | 1.5×10⁻³ | 4.4×10⁻¹³ |
| FKEM, 200 | 6.4×10⁻⁴ | 1.5×10⁻³ | 4.3×10⁻¹³ |
| SVD rank 5, 200 | 6.9×10⁻⁴ | 1.5×10⁻³ | 4.3×10⁻¹³ |
| FKEM, 150 | 6.4×10⁻⁴ | 1.5×10⁻³ | 4.3×10⁻¹³ |
| SVD rank 5, 150 | 6.5×10⁻⁴ | 1.5×10⁻³ | 4.3×10⁻¹³ |

## Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The FoM
checks measure no times; set the count per MPI rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Check the Fisher arithmetic without CAMB, on synthetic
matrices and data vectors.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fisher_noise.py
```

The output (excerpt):

```text
test_fisher_noise.py::test_toy_example_of_the_note
  toy: R_o^2 = 0.333333, first order 0.05 against exact ratio 1.0408
PASSED
...
============================== 13 passed in 1.46s ==============================
```

For a worked 3×3 matrix, the test prints the first-order estimate and
the exact FoM ratio. With synthetic noise, the mean estimated variance
divided by the injected variance should be consistent with 1. For a
smooth vector, halving the stencil spacing should reduce the
fourth-difference estimate by a factor of 16.

The same file checks the exact shear-calibration derivatives against
five-point evaluations. It also checks bounded Gaussian draws, including
a coupled amplitude cut. These assertions test the estimator; the next
steps measure the numerical forecast itself.

**Step :three:**: Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/lsst_y1/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/lsst_y1/chains/fom_ladder/shear

**Step :four:**: Reproduce the 3×2pt forecast with the same short
global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/lsst_y1/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/lsst_y1/chains/fom_ladder/3x2pt

Each run writes its derivative settings, selected columns and
estimates to `fisher/fom_accuracy.tsv` and to the settings files next
to it. The `# selected Fisher setting` line of the table names the
selected setting.

**Run the stencil check** (the section
[Non-Limber early exits inside a derivative stencil](#fom_stencil)):
the fourth-difference norm for $`w_0`$, $`w_a`$ and `LSST_B1_5`, with
FKEM and rank-five SVD. These steps use the threads set at the start of
this section.

**Step :one:**: Run the stencil check.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k 'TestNonLimberTolerance and (stencil or handoff or svd_noise)'
```

# Frozen regression and likelihood checks <a name="frozen_regression"></a>

These checks catch unintended changes to the predictions. The frozen
regression tests evaluate each example at fixed parameters and compare
its χ² with the value stored in `tests/frozen/` (the section
[Regression against a frozen snapshot](#test_snapshots)). The
likelihood check computes the 3×2pt χ² again with numpy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

## Running the frozen regression and likelihood checks <a name="frozen_regression_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
race-condition check needs at least two threads.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the frozen regression tests for cosmic shear,
2×2pt and 3×2pt.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit χ² and the fit χ² of this run at the same parameters,
  with an allowed drift $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit χ² of the fiducial evaluated on its own and after nine other
  points, with an allowed drift $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations.

The output (excerpt):

```text
test_examples.py::TestExample1CosmicShear::test_1_chi2_matches_frozen_reference
  evaluating the fiducial point ...
------------------------------------------------------------------
TEST 1: example1 (cosmic shear, NLA) chi2 vs frozen reference
  chi2 (this run)     = 0.006802
  frozen reference    = 0.006802
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
    ...
PASSED
...
======================== 12 passed in 147.37s (0:02:27) ========================
```

**Step :three:**: Check the mask and the likelihood calculation
independently.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_native_likelihood.py
```

The output (excerpt):

```text
test_native_likelihood.py::test_mask_data_and_quadratic_form
PASSED
...
============================== 2 passed in 5.41s ===============================
```

The test reads the mask, the data vector and the covariance named in
the frozen 3×2pt `.dataset` file. It keeps the rows that pass the mask
and solves $`C\,x = r`$ with numpy for a known residual $`r`$. The
compiled likelihood must give the same
$`\chi^2 = r^{\mathsf T} C^{-1} r`$. A reader that inverts the full
covariance, instead of the block of kept rows, fails the test.

A second check scores the theory vector returned by the likelihood
again and requires the same Cobaya log-likelihood at that point.

# The sector-ladder cache check <a name="cache_ladder"></a>

Between evaluations, CosmoLike reuses the internal tables whose input
parameters did not change instead of rebuilding everything, and a
reuse bug returns a prediction that belongs to an earlier parameter
point. This check requires exact cache behavior: every parameter step
must change the prediction, and the same ladder walked in reverse must
reach the same final vector bit for bit. The CosmoLike core README
explains the shared mechanism in its section
"The sector-ladder cache check".

CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration).

A second model walks the ladder in reverse order. After a step that
changes every sector at once, a return to the final point must
reproduce the stored vector and $`\chi^2`$.

Each shear-calibration step changes the multiplicative shear
calibrations $`m_i`$ of the source bins $`i`$. The step must multiply each
entry of the prediction by the ratio of its new to its old calibration
factor, with a relative error of at most $`10^{-12}`$. The factor of an
entry depends on its probe:

- cosmic shear ($`\xi_\pm`$ of source bins $`i`$ and $`j`$): $`(1+m_i)(1+m_j)`$;
- galaxy–galaxy lensing ($`\gamma_t`$ with source bin $`j`$): $`(1+m_j)`$;
- galaxy clustering ($`w(\theta)`$): no factor, so these entries stay the same.

Setting the parameters to the values they already have must keep the
vector the same bit for bit.

**Table 27.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

## Running the sector-ladder cache check <a name="cache_ladder_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the cache checks. Run one of these alternatives.

NLA and TATT:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

NLA only:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

The output (excerpt):

```text
test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
  example2, NLA: forward parameter order. Cobaya caching is bypassed; native caches are tested.
    changing As_1e9, H0, omegam
      step 1: PASS data vector changed after the parameter update
      step 2: PASS data vector changed after the parameter update
    ...
PASSED
========================= 1 passed in 63.52s (0:01:03) =========================
```

# The per-observable multiplier check <a name="native_multiplier_test"></a>

**What it tests.** Each observable has its own multiplier,
`integration_accuracy_ss`, `integration_accuracy_gs` or
`integration_accuracy_gg`, which scales its number of
integration nodes on top of the global level. This test checks the
wiring of those keys: that each one reaches the integral of its own
observable and no other, and that the code notices a change. A key
that changed the wrong part of the data vector, or a cache that kept an
old result, would pass every accuracy check.

**How.** The test takes the frozen 3×2pt configuration at its frozen
point, at integration level 0. The setter changes only the integration
rules, after Cobaya has supplied the power spectra, so every comparison
shares the same spectra, redshift distributions and parameters; only
the quadrature changes. The test then checks that:

- raising one multiplier to 2 changes that observable's block of the
  data vector ($`\xi_\pm`$ for ss, $`\gamma_t`$ for gs, $`w(\theta)`$ for
  gg) and leaves every other block identical bit for bit;
- for gs and gg, which this project computes with the non-Limber FKEM
  method, the multiplier also reaches the two Limber integrals that FKEM
  uses as inputs;
- setting the multiplier back to 1 restores the first vector bit for
  bit, so no cache keeps the old result;
- setting `integration_accuracy_gs: 2` in the yaml and through the
  accuracy setter of the notebook wrapper gives the same vector bit for
  bit;
- a multiplier of 0, −1, nan or inf stops the run with an error that
  names the setting and says it must be finite and positive.

## Running the per-observable multiplier check <a name="native_multiplier_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the test.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_projection_quadrature.py
```

# Setting sequences <a name="setting_sequences"></a>

Interactive work, a notebook for example, changes settings on an
already initialized likelihood instead of restarting Python, and a
missed internal reset would then leave part of the prediction at the
old setting. This check requires bit-for-bit agreement with a clean
start for every supported change, and a clear refusal for every change
the loaded data layout cannot survive. The CosmoLike core README
explains the shared mechanism in its section
"Setting sequences".

The comparison runs against a new process that saw only the final
settings, and a refusal must print a message that names the required
reinitialization.

The sequences start from the cosmic-shear example (five source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

**Native table ownership.** A loaded table belongs to the configuration
that installed it: after a switch, the prediction must stay valid or
the native code must stop with a message that names the fix. The
ownership check runs transitions, each in its own worker process, for
loaded survey data,
angular bins, baryon principal components and FAST-PT tables.

## Running the setting sequences <a name="setting_sequences_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the setting sequences.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Each `change` line gives the operation and its arguments. For a
supported change, the line with the number of entries and
`in-process == fresh` compares the vector with that of a separate
process at the same setting. A rejected change passes only when the
child process exits with an error and prints the required message. The
summary prints that message.

For example, the source-bin sequence reports:

```text
step 2: 1872 entries, in-process == fresh
PASS step 2: exact equality, no numerical tolerance
step 3: 1300 entries, in-process == fresh
PASS step 3: exact equality, no numerical tolerance
```

Here the number of source bins goes back from six to five.

**Step :three:**: (optional) List the exact pytest node IDs that can be
selected, without evaluating a model.

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/lsst_y1/tests/data_vector/test_cache_consistency.py
```

The output (excerpt):

```text
data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_tatt
data_vector/test_cache_consistency.py::TestSettingSequences::test_S10_second_model_after_initial_setup
...
13 tests collected in 0.01s
```

The empty `addopts` turns off the default verbose options of the
project for the listing. To run one test, copy a printed
`file::class::method` after `pytest -s -v`, with the project path of
Step :two:.

**Step :four:**: Run the transitions of the ownership check.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_cache_transitions.py::test_native_cache_transition
```

The output (excerpt):

```text
test_cache_transitions.py::test_native_cache_transition[data-]
  PASS data: all reset and restoration assertions passed
PASSED
...
============================== 8 passed in 45.07s ==============================
```

Each case name is printed in brackets. Valid round trips must exit
with status zero. Wrong bin edges, missing baryon components and
out-of-date FAST-PT tables must exit with status 1 and print the
message for that case. The pass line says which outcome the test checked.

# The photo-z convention checks <a name="photoz_conventions"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors, and the analysis reads the resulting source and lens
redshift distributions $`n(z)`$ from tabulated files. Those files do
not state where each tabulated value sits inside its bin or how to
interpolate between rows, so the code fixes these conventions, and
this check measures how much each alternative convention moves the
prediction. The interpolation alternatives sit far below the survey
precision; only the half-bin shift of the z-column reading matters.
The CosmoLike core README explains the shared mechanism in its section
"Photo-z convention checks".

The test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process. Table 28 lists the conventions.

**Table 28.** Redshift-distribution conventions: the default and the
tested alternatives.

| Setting | LSST Y1 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of the n(z) files as left bin
edges. It therefore places each tabulated value at the center of its
bin. The sample-point alternative places each value at the listed
redshift, half a bin width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again (Table 29).

<!-- results: photoz_conventions -->
**Table 29.** Fit χ² of the default convention and distance of each
alternative from it, at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | χ² = 6.9×10⁻³, the [frozen reference](../frozen/reference_chi2.json) |
| linear | Δχ² = 6.6×10⁻⁴ |
| Steffen | Δχ² = 1.7×10⁻⁵ |
| Z_MID | Δχ² = 2.60 |

[Saved measured values](figures/photoz_conventions_example1.json)

![The Z_LOW vs Z_MID reading of the n(z) z column](figures/photoz_zmid_dxi.png)

**Figure 14.** Change of the cosmic-shear prediction when the code
reads the z column of the n(z) files as sample points (`Z_MID`) instead
of left bin edges (`Z_LOW`).

![Linear and Steffen n(z) interpolation vs cubic spline](figures/photoz_interp_dxi.png)

**Figure 15.** Change of the cosmic-shear prediction with linear and
Steffen interpolation of n(z), against the cubic spline.

## Redshift-table state <a name="nz_cache_roundtrip"></a>

The round-trip check runs on synthetic redshift histograms, without
CAMB. It changes one reading convention, reconstruction or
interpolation choice at a time; the sampled curves and their bin means
must update, and restoring the choice must recover the original values
bit for bit.

## Running the photo-z convention checks <a name="photoz_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

The output (excerpt):

```text
test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
  chi2 report (example1, NLA):
    default: chi2 = 0.006802 (frozen reference 0.006802)
    linear  : chi2 = 0.006208, delta^T C^-1 delta vs default = 6.574517e-04
    steffen : chi2 = 0.006562, delta^T C^-1 delta vs default = 1.662395e-05
    Z_MID   : chi2 = 2.646327, delta^T C^-1 delta vs default = 2.599390e+00
PASSED
============================== 1 passed in 13.15s ==============================
```

**Step :three:**: (optional) Regenerate Figures 14 and 15. Run one of these
alternatives.

Into `projects/lsst_y1/chains/generate_photoz_convention_figure/`:

```bash
python projects/lsst_y1/tests/data_vector/generate_photoz_convention_figure.py
```

The command writes `photoz_zmid_dxi.png` and `photoz_interp_dxi.png`
there; `--output-dir` names another folder.

The two published PNGs (developers), overwritten in their folder:

```bash
python projects/lsst_y1/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir projects/lsst_y1/tests/data_vector/figures
```

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default cubic spline with left bin edges, the
sample-point (`Z_MID`) reading, linear interpolation and Steffen
interpolation. Each panel compares one pair of source bins with the
default prediction. The command does not save the prediction vectors.
Each figure run therefore evaluates the models again.

**Run the redshift-table state checks** (the section
[Redshift-table state](#nz_cache_roundtrip)). These steps use the threads set at the start of this section.

**Step :one:**: Run the synthetic histogram checks. Run one of these
alternatives.

Every synthetic histogram check:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nz_cache_roundtrip.py
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_zmid_convention_round_trip[False-0-3]
PASSED
...
============================== 16 passed in 0.27s ==============================
```

Each test name gives the choice under test, and each pass line names
the restored convention or interpolation.

Only the histogram-plus-Akima reconstruction, on uniform and irregular
redshift bins:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nz_cache_roundtrip.py::test_histogram_reader_refinement
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_histogram_reader_refinement[False-3]
  PASS uniform histogram: preparation factor 3, lookup refinements agree at rtol=atol=2e-13; requested thread limits 1 and 8 give exactly equal results
PASSED
...
============================== 6 passed in 0.15s ===============================
```

Its cases compare 2,001 evaluation points. Each pass line
gives the bin spacing and the preparation factor. A finer lookup table
must agree within relative and absolute tolerances of
$`2\times10^{-13}`$. Going from one OpenMP thread to the configured
thread count must give exactly equal arrays.

# Baryonic feedback checks <a name="baryon_checks"></a>

Baryonic feedback is the change of the small-scale matter power by
gas processes in halos, which the likelihood represents with optional
feedback models. These checks measure the numerical error of the MCMC
settings with each feedback model turned on, and they confirm that
each feedback prediction still equals its frozen value. The CosmoLike
core README explains the shared mechanism in its section
"Baryonic feedback: accuracy and drift".

The test script labels the accuracy checks BF and the drift tests BD.

The suppression-table check applies an external
suppression table to the nonlinear power. It checks that the linear
power stays the same and that clearing the table restores the
nonlinear power of the default calculation.

## Running the baryonic feedback checks <a name="baryon_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

The output (excerpt):

```text
test_matter_power.py::TestBaryonAccuracyAdvisory::test_bf0_one_knob_at_a_time
  building the default model (spk akino) ...
  evaluating (writes the synthetic vector) ...
  building the pushed model (accuracyboost 1->3) ...
  evaluating against the synthetic vector ...
    ...
PASSED
...
================= 8 passed, 17 deselected in 250.87s (0:04:10) =================
```

**Step :three:**: Check the frozen feedback predictions and the external
suppression table.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"
```

The output (excerpt):

```text
test_matter_power.py::TestBaryonDrift::test_bd1_spk_power_law
  evaluating the fiducial point ...
------------------------------------------------------------------
DRIFT: BD1: SP(k), power-law fb relation
  chi2 against the frozen feedback vector = 0.000000
    ...
PASSED
...
================ 8 passed, 17 deselected, 2 warnings in 57.11s =================
```

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value.
The repeatability checks evaluate the same point on its own and again
after nine other evaluations, with the configured OpenMP threads, and
compare the two scores. The test script labels the drift checks E1
(shear) and E3 (3×2pt), and the repeatability checks E2 and E4.

The repeatability check compares scores at one thread setting; the
distance between the EMUL2 and CAMB predictions belongs to the section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

## Running the frozen emulator checks <a name="advisory_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
repeatability checks compare scores at this thread count.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the drift and repeatability checks of cosmic shear
and 3×2pt.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The shear check printed:

```text
  chi2 (this run)     = 0.029684
  frozen reference    = 0.029684
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
```

The absolute drift of the score must be below 0.2. If the check
fails, inspect these items before you replace any reference:

- the frozen input;
- the [reference score](../frozen/reference_chi2.json);
- the installed emulator weights;
- the likelihood settings.

**Read a repeatability result.** For the same shear model:

```text
  fresh-model chi2    = 0.02968368
  10th of 10 in a row = 0.02968368
  |delta chi2|        = 0.00000000   (consistent)
```

The two scores must agree within $`10^{-4}`$. If they do not, rerun the
reported pytest node (the `file::class::method` name of the test) with
the same thread settings. Then inspect the cached state that the
parameter changes in between leave behind.

# Scale-cut diagnostics <a name="scale_cut_diagnostics"></a>

A scale cut removes the data points that depend on wavenumbers outside
the trusted range of the matter-power model, and choosing one requires
knowing which wavenumbers each observable responds to. These
diagnostics compute that response for the shear observables; they
describe the sensitivity of the measurement and remove no survey bins.
The checks require finite responses and cumulative responses that stay
between $`-10^{-6}`$ and 1.01, with the margins allowing for
integration error near the endpoints.

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, a notebook can compute the response of a shear
spectrum $`C_\ell`$ or correlation function $`\xi_\pm(\theta)`$ to the
matter power at each wavenumber, per logarithmic wavenumber and
normalized. The cumulative response is the fraction of the *absolute*
response below a chosen wavenumber.

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

**Figure 16.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses, each divided by its largest absolute
value over the plotted range; bottom: cumulative fraction of the
absolute response, from low to high wavenumber.

The default grid has 497 logarithmically spaced wavenumbers plus the
three wavenumbers of the pytest checks ($`k`$ = 0.05, 0.2 and
1 $`h/\mathrm{Mpc}`$). Refining from 252 to 500 total samples barely
changes the interpolated signed curves, so the grid has converged.

For source bins 1 and 2 at 54 arcmin,
modes up to $`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give most of the absolute
$`\xi_+`$ response and almost none of the $`\xi_-`$ response (Figure 16,
bottom).
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The UV-fraction cut splits the power spectrum of each lens bin at
$`k_{\rm max}/D(z)`$ into a low-wavenumber (IR, infrared) and a
high-wavenumber (UV, ultraviolet) part. Here $`k_{\rm max}`$ is the cut
at $`z = 0`$, in $`h\,\mathrm{Mpc}^{-1}`$, and $`D(z)`$ is the linear
growth factor normalized at zero redshift. The cut projects both parts into angular bins and keeps
bins, from large angles down, until the UV fraction reaches 5%.

The test runs the cut with three projection methods: Limber, FKEM and
low-rank SVD (the section [The non-Limber checks in ΛCDM](#nonlimber_checks)
defines them).

**Which modes contribute to clustering at a nonzero quadratic bias?**
The test evaluates FKEM and rank-16 SVD at the fiducial of the section
[The quadratic-bias study](#nonlimber_bias_study). It sets
`lmax_nonlimber` and `nonlimber_lowrank_lmax` both to 250 and turns
both early exits off (the section
[The non-Limber to Limber transition](#nonlimber_projection)); Figure
17 shows the result.

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber maximum multipoles](figures/nonlimber_bias250/clustering_windows.png)

**Figure 17.** High-wavenumber (UV) fraction of the clustering power and
of the angular correlation in the third lens bin, for FKEM and rank-16
SVD with `lmax_nonlimber` and `nonlimber_lowrank_lmax` both set to 250.

For each cutoff $`k_{\rm cut}`$ (a value of $`k_{\rm max}`$ above: the cut at
$`z = 0`$ in $`h\,\mathrm{Mpc}^{-1}`$, applied at $`k_{\rm cut}/D(z)`$), the
native code splits the signal into the IR and UV terms, and Figure 17 plots the fraction
$`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$ at 513 logarithmically spaced
cutoffs. The survey mask stays fixed.
[Arrays for all five lens bins](figures/nonlimber_bias250/clustering_windows.npz)

## Running the scale-cut diagnostics <a name="scale_cut_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the shear checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py
```

The output (excerpt):

```text
test_scale_cut_diagnostics.py::test_dlnC_ss_dlnk
PASSED
...
============================== 4 passed in 5.04s ===============================
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space and compare single calculations with the
  matching batch entries.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

For nonempty EE entries, the result at the largest cutoff must be at
least that at the smallest, within $`10^{-6}`$. The Fourier grid includes
$`\ell=3`$ and 10 to test the low-multipole integration branch.

**Step :three:**: Evaluate the frozen shear model and save the
shear-response PNG, with an array file next to it.

```bash
python projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/scale_cut_responses.png
```

**Step :four:**: Redraw from the arrays of Step :three: without
evaluating a model.

```bash
python projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/scale_cut_responses.png
```

**Run the clustering scale cuts** (the section
[Clustering scale cuts](#clustering_scale_cuts)). These steps use the threads set at the start of this section.

**Step :one:**: Run the Limber, FKEM and low-rank SVD projections together.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

The output lists the residual $`w_{\rm IR}+w_{\rm UV}-w`$, the maximum
UV fraction and each lens bin's smallest kept angle. With the cut off,
the code must recover the unfiltered $`w(\theta)`$: exactly for Limber,
within the test tolerances for the non-Limber engines. A tighter cut
must keep a subset of a looser cut's angular bins.
Restoring the original settings must recover the initial data vector
bit for bit.

Part of the output for the FKEM engine (the Limber and SVD blocks have
the same lines):

```text
    FKEM: driver 0.037 s, 5 lens bins x 26 angular bins
    FKEM, lens bin 0: max |w - w_gg_tomo|/max|w_gg_tomo| = 1.91e-05
    ...
    FKEM, k_max = 0.1: max |w_IR + w_UV - w|/(|w_IR| + |w_UV|) = 3.491e-14
    ...
    FKEM: w_gg_scale_cuts_tomo, 13 cuts in 0.49 s
    FKEM, k_max = 20.0: max UV fraction = 1.972e-04
    FKEM, lens bin 0: theta_min [arcmin] = 900 900 516 516 167 133 106 67.3 53.7 42.8 34.1 21.7 2.83
    ...
PASSED
```

**Step :two:**: Recompute the window curves and Figure 17 in a fresh
directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output /tmp/lsst_bias250
```

**Step :three:**: Redraw from the saved arrays without evaluating a
model.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output /tmp/lsst_bias250
```

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. These checks measure
that difference where the analysis sees it, in the predicted data
vectors, as the distance $`\Delta\chi^2`$ with the survey precision.
Because two models are compared, the pass conditions are structural:
the distances must be finite and nonnegative, and turning feedback on
must change the prediction.

**Mechanism.** Test NL1 predicts cosmic shear and test NL2 predicts the
full 3×2pt data vector, at the same cosmologies. At each point,
three calculations of the nonlinear matter power use the same linear
CAMB power, intrinsic alignments, redshift distributions and scale
cuts. Table 30 lists the three calculations.

**Table 30.** The three nonlinear prescriptions.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$, where EE2 has no boost, the EE2 prediction uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

Each HMCode prediction is scored against the EE2 prediction with the
$`\Delta\chi^2`$ of the section
[How accurate is accurate enough](#accuracy_rule), on the selected
mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

<!-- results: hmcode2020_vs_ee2 -->
**Table 31.** Distance of each HMCode2020 prediction from EE2: median
and range over the cosmologies, with the frozen survey mask.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 43.83 (1.04–76.07) | 161 (27.98–229) |
| 3×2pt | 46.45 (1.50–83.12) | 167 (29.03–241) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 18.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at the cosmologies of Table 31.
[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

## Running the HMCode2020 and EuclidEmulator2 comparison <a name="halofit_ee2_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run cosmic shear and 3×2pt with the frozen survey mask.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The output (excerpt):

```text
test_matter_power.py::TestHalofitVsEE2::test_nl1_halofit_vs_ee2_cosmic_shear
  EE2 cosmology  1/10 evaluated (1.51 s)
  EE2 cosmology  2/10 evaluated (1.40 s)
  EE2 cosmology  3/10 evaluated (1.42 s)
  EE2 cosmology  4/10 evaluated (1.43 s)
    ...
PASSED
...
================= 2 passed, 23 deselected in 116.88s (0:01:56) =================
```

The two files in `projects/lsst_y1/chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. In a run of [run_end_to_end.sh](run_end_to_end.sh), they go
to `nonlinear_comparison/frozen/` of the run folder. The option
`--mask=ones` repeats the check with every data-vector element and
writes a separate pair of tables under `ones/`.

**Step :three:**: Redraw the prediction distances from the two saved
tables: in `projects/lsst_y1/chains/nonlinear_comparison/frozen` after
Step :two:, in
`projects/lsst_y1/chains/data_vector_tests/JOB_ID/nonlinear_comparison/frozen`
after an end-to-end run.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --redraw projects/lsst_y1/chains/nonlinear_comparison/frozen
```

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
The shared checks (the CosmoLike core README, section "The CFASTPT vs FAST-PT sweep")
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

The sweep runs on three likelihoods: cosmic shear, 3×2pt and 2×2pt.
In the 3×2pt sweep, the frozen configuration fixes the one-loop bias
amplitudes (`LSST_B2_*`) at zero, so the sweep scores only the
intrinsic-alignment tables, on the larger data vector. In the 2×2pt
sweep, it scores the TATT tables through galaxy–galaxy lensing alone.

The frozen FAST-PT checks also compare the fit χ² with its own frozen
reference (allowed drift 0.2) and print the difference of the two fit χ² values, FAST-PT minus
CFASTPT, next to its frozen value.

`--mask` accepts these LSST Y1 scale-cut masks. The masks M1 to M6 are
the files `data/lsst_y1_M1_GGLOLAP0.05.mask` to
`data/lsst_y1_M6_GGLOLAP0.05.mask`.

- `frozen` (default): the M1 mask of the frozen snapshot, which keeps
  959 of the 1,560 data points;
- `M2` to `M5`: masks that cut more points, keeping 854, 749, 659 and
  569 points in that order;
- `M6`: a mask that cuts fewer points, keeping 1,378;
- `ones`: keeps every point.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over points shared by both implementations. Each
entry of Table 32 is the largest prediction distance from CFASTPT over
those points, with the frozen mask. The refined calculation doubles
the two grid boosts of the Python FAST-PT block from 1 to 2:
`accuracyboost`, the density of its output table, and
`internal_accuracyboost`, the density of its convolution grid.

<!-- results: fastpt_grid_accuracy -->
**Table 32.** Largest distance from CFASTPT over the TATT points, at the
MCMC CAMB and CosmoLike settings, with the default and the refined
FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 1.9×10⁻⁴ | 1.5×10⁻⁴ |
| 3×2pt | 2.1×10⁻⁴ | 1.9×10⁻⁴ |
| 2×2pt | 4.7×10⁻⁵ | 4.7×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

**Figure 19.** CFASTPT against the default and the refined FAST-PT grids
at the TATT points, at the MCMC and at the raised numerical settings.
Values recorded as zero are drawn at $`5\times10^{-7}`$.

Table 32 lists the largest distance at the MCMC settings, with the
default and the refined FAST-PT grids; Figure 19 shows both the MCMC
and the raised numerical settings. The test requires every recorded
distance to stay below $`\Delta\chi^2 = 0.2`$.

## Running the CFASTPT vs FASTPT comparison <a name="cfastpt_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times, so the thread count does not change its result.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Compare the two implementations at the default CAMB and
CosmoLike settings.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fastpt.py
```

The output (excerpt):

```text
test_fastpt.py::TestFastptTatt::test_9_fastpt_example1_tatt
  evaluating the fiducial point ...
------------------------------------------------------------------
TEST 9: example1 (cosmic shear, TATT+FASTPT) chi2 vs frozen reference
  chi2 (this run, FASTPT)  = 0.006439
    ...
PASSED
...
```

**Step :three:**: Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fastpt.py --high=1
```

**Step :four:**: Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.png
```

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build. The original code:

- rebuilt the emulator at every call;
- ran its interpolation loops serially;
- could not hold the 111 redshifts the likelihood requests in its fixed
  101-redshift buffer;
- leaked memory.

The Cocoa build constructs the emulator once, caches its data,
evaluates in parallel and interpolates bilinearly instead of
bicubically. The change of interpolation is why these tests compare the
final shear prediction of that build with the unmodified EE2 code. The
README of the modified build, `external_modules/code/euclidemu2/README.md`,
section "Cocoa modifications to EuclidEmulator2", has the details.

The tests pass when:

- the shear prediction distance stays below $`\Delta\chi^2 = 0.2`$ at
  every cosmology (Figure 20);
- the repeated-evaluation check gives the same result after nine other
  cosmologies.

The CosmoLike core README explains the shared mechanism in its section
"The EE2 modification tests".

EE2 multiplies the linear matter power by a nonlinear boost. The
Cocoa C++ implementation interpolates the redshift, wavenumber and
principal-component entries in parallel, and the threads share no
interpolation state that they modify.

The modified build keeps its C++ implementation in `src/emulator.cxx`
and its Python interface in `src/euclidemu2.pyx`, under
`external_modules/code/euclidemu2/`.

Cocoa returned identical boost arrays at 1, 4 and 8 OpenMP threads. On
the likelihood's grid of 111 redshifts by 1,500 wavenumbers, the boost
differs only slightly from the unmodified boost; the
[record](figures/ee2_modifications/ee2_timing.json) holds the largest
difference.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Figure 20.** Shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.
Color: the shear prediction distance Δχ², computed after the projection
with the survey covariance.

## Running the EE2 modification tests <a name="ee2_tests_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The
comparison with the unmodified code times EE2 at its own thread counts.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :two:**: Run the comparison with the unmodified EE2 code and the
repeated-evaluation check.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py::TestEE2Modifications
```

The output (excerpt):

```text
test_matter_power.py::TestEE2Modifications::test_x18_ee2_modifications_vs_original
  cocoa cosmology  1/10
  cocoa cosmology  2/10
  cocoa cosmology  3/10
  cocoa cosmology  4/10
    ...
PASSED
...
========================= 2 passed in 63.99s (0:01:03) =========================
```

The first check prints the ten shear prediction distances to the
unmodified EE2 code and their maximum. Pytest skips the check
if the local checkout lacks commit `ff59f66` of the unmodified code. The
second check evaluates the fiducial on its own and again after nine
other evaluations. The two fit χ² values agree to eight printed
decimals.

**Step :three:**: Repeat the matched comparison in a new directory.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/lsst_ee2
```

**Step :four:**: Redraw without evaluating cosmologies, from the saved
vectors and record of Step :three:.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/lsst_ee2
```

[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendix <a name="appendix"></a>

## :interrobang: FAQ: What do the terms of this guide mean? <a name="terms"></a>

- **Tomographic bins**: the galaxies split into redshift bins, five
  source bins (whose shapes are measured) and five lens bins (whose
  positions are counted).
- **Probes**: the two-point correlation functions of the data vector.
  $`\xi_\pm(\theta)`$ (cosmic shear) correlate the shapes of source
  galaxies in two source bins; $`\gamma_t(\theta)`$ (galaxy–galaxy
  lensing) is the tangential shear of source galaxies around lens
  galaxies; $`w(\theta)`$ (galaxy clustering) correlates the positions of
  lens galaxies.
- **Cosmic shear, 2×2pt, 3×2pt**: the likelihoods. Cosmic shear uses
  $`\xi_\pm`$; 2×2pt uses $`\gamma_t`$ and $`w(\theta)`$; 3×2pt uses all three.
- **IA, NLA, TATT**: intrinsic alignments (IA) are the alignments of
  galaxy shapes by the tidal field, which add to the lensing signal. NLA
  (nonlinear alignment) models them with an amplitude $`A_1^1`$ and a
  redshift power-law index $`A_1^2`$. TATT (tidal alignment and tidal
  torquing) adds a tidal-torquing amplitude $`A_2^1`$, its index $`A_2^2`$
  and a density weighting $`b_{\rm TA}`$.
- **Limber, non-Limber, FKEM**: the Limber approximation projects the
  three-dimensional power spectrum with one wavenumber per distance; a
  non-Limber projection keeps the integral over wavenumber, with
  spherical Bessel functions. FKEM is the non-Limber method of Fang,
  Krause, Eifler and MacCrann ([arXiv:1911.11947](https://arxiv.org/abs/1911.11947)),
  explained in the section [The non-Limber checks in ΛCDM](#nonlimber_checks).
- **Early exit**: below `lmax_nonlimber`, the non-Limber calculation of a
  lens bin or a lens–source pair stops once it agrees with Limber within
  a tolerance (`nonlimber_tolerance_gg`, `nonlimber_tolerance_gs`); the
  section [The non-Limber to Limber transition](#nonlimber_projection)
  explains it.
- **EE2**: EuclidEmulator2, an emulator of the gravity-only nonlinear
  matter power spectrum.
- **$`\Delta\chi^2`$**: the distance between two predicted data vectors,
  weighted by the survey covariance (the section
  [How accurate is accurate enough](#accuracy_rule)).
- **MCMC and postprocessing settings**: the MCMC settings are the
  numerical settings a chain (Markov chain Monte Carlo) runs with. The
  postprocessing (post) settings are stricter settings applied after the
  chain, when its samples are evaluated again and reweighted (importance
  sampling).
- **w0waCDM, CPL**: ΛCDM with a dark-energy equation of state that
  changes with the scale factor $`a`$, $`w(a) = w_0 + w_a(1 - a)`$, the
  Chevallier–Polarski–Linder (CPL) form. ΛCDM is $`w_0 = -1`$, $`w_a = 0`$.
- **FoM**: the figure of merit of a Fisher forecast, the inverse area of
  the forecast ellipse of a parameter pair (the section
  [What the FoM measures](#fom_definition)).

## :interrobang: FAQ: What does the end-to-end run do? <a name="run_stages"></a>

The run is ten stages. `run_end_to_end.sh` holds stage 0 and sources four
part scripts for the others: [run_numerical_accuracy.sh](run_numerical_accuracy.sh)
(stages 1, 2, 4, 5 and 6), [run_frozen_regression.sh](run_frozen_regression.sh)
(stage 3), [run_hybrid_emulator.sh](run_hybrid_emulator.sh) (stage 7) and
[run_fom_convergence.sh](run_fom_convergence.sh) (stage 8). Stage 9, the
figures, runs at the end of the part each figure belongs to.

- **Stage 0, checks**: the workers, the baseline yamls, the unit tests and
  the w0wa replays (`generate_frozen_reference.py`, the shared unit tests,
  `test_w0wa_accuracy.py`).
- **Stage 1, samples**: the test points, drawn from the Fisher summaries
  (`fisher_region.py`, `generate_frozen_reference.py`; the section
  [Cosmologies and nuisance parameters](#native_integration_points)).
- **Stage 2, selections**: the MCMC and postprocessing settings
  (sections [Native integration](#native_integration_accuracy),
  [non-Limber checks](#nonlimber_checks), [grid checks](#grid_checks)),
  in this order:
  1. the non-Limber MCMC setting (`nonlimber_settings_scan.py`);
  2. the native integration (`test_accuracy.py`);
  3. the non-Limber postprocessing setting (`nonlimber_settings_scan.py` again);
  4. Limber at every multipole (`nonlimber_limber_scan.py`);
  5. the radial grid density (`nonlimber_boost_scan.py`);
  6. the galaxy-bias engines (`test_nonlimber.py`);
  7. the grid checks (`accuracy_grid_scan.py`);
  8. the joint refinement of `lmax_nonlimber` and the integration level
     (`nonlimber_joint_refinement.py`).
- **Stage 3, fiducial checks**: the frozen snapshots, FAST-PT, the photo-z
  conventions, the scale cuts and HMCode2020 against EE2 (pytest of this
  folder, `generate_photoz_convention_figure.py`,
  `test_scale_cut_diagnostics.py`, `test_matter_power.py`; the section
  [Regression against a frozen snapshot](#test_snapshots)).
- **Stage 4**: the [N-random-models check](#nmodels_check)
  (`generate_frozen_reference.py`, `test_accuracy.py`).
- **Stage 5**: the [postprocessing cost diagnostic](#accuracy_cost)
  (`test_accuracy.py`, `cost_diagnostic_table.py`).
- **Stage 6**: [ΛCDM against w0waCDM](#numerical_accuracy_w0wa), the
  CosmoLike postprocessing and the w0waCDM columns of Table 1
  (`test_w0wa_accuracy.py`, `score_w0wa_broad_baseline.py`,
  `score_w0wa_table1_post.py`).
- **Stage 7**: the [hybrid-emulator test](#hybrid-emulator-accuracy-test),
  EMUL2 against CAMB (`compare_emulator_camb.py`).
- **Stage 8**: the [FoM convergence](#fom-convergence) screens, only with
  `--with-fisher` (`check_fom_convergence.py`).
- **Stage 9**: the figures (the `plot_*.py` scripts).

After a run, [publish_run.sh](publish_run.sh) copies its records into
`tests/` (developers, [Publishing a run's records](#publish_run)), and
[update_readme_results.py](update_readme_results.py) writes every table
and figure of this guide from them ([Updating every figure and table of
this README](#readme_update)).

## How the priors shape the focused points <a name="focused_covariance"></a>

A prior affects both the **shape of the region** and **which points are
kept**. For example, the shear data alone allow a change in $`H_0`$ to
compensate for changes in $`n_s`$ and $`A_s`$. A limit on $`n_s`$ then
restricts $`H_0`$ as well. Rejecting a point outside the priors leaves
the original Fisher ellipse unchanged. To find the ellipse within the
priors, the test estimates the covariance $`C_{\rm b}`$ of all the
allowed parameters together: the covariance of the Fisher Gaussian cut
to the prior box (b for bounded).

**How the weights undo a narrower proposal.** Let $`x=\theta-\theta_0`$
be the displacement of the sampled parameters $`\theta`$ from the
fiducial point $`\theta_0`$. The joint Fisher matrix $`F`$ includes the
curvature of the Gaussian priors once. When a marginal standard
deviation exceeds the width of a flat prior, most draws along that
coordinate can miss the allowed range. The test therefore uses
importance sampling: it draws from a narrower Gaussian, the proposal,
with precision $`G=F+D`$, and weights each draw. The diagonal matrix $`D`$
adds precision only along those coordinates.

Let $`p_F`$ be the Gaussian density with precision $`F`$ and $`q_G`$ the
proposal density with precision $`G`$, both centered at $`x = 0`$. For a
positive definite $`F`$ (every eigenvalue positive, so $`p_F`$ is a proper
density), the weight of a draw inside the prior limits is the ratio of
the two densities,

```math
w(x) = \frac{p_F(x)}{q_G(x)}
     = \sqrt{\frac{\det F}{\det G}}\,
       \exp\!\left(\frac{1}{2}x^{\mathrm T}D x\right).
```

The **positive sign** cancels the extra factor
$`\exp(-x^{\mathrm T}D x/2)`$ in the proposal. A point half as frequent
relative to the center receives twice the center's weight. The determinant
factor is common to all points and cancels when the weights are
normalized. Points outside the allowed region keep zero weight.

Let $`x_i`$ be the draws and $`w_i = w(x_i)`$ their weights, where $`i`$ and
$`j`$ count the draws. With the normalized weights
$`\hat w_i=w_i/\sum_j w_j`$, the test computes the mean displacement and
the covariance,

```math
\bar x = \sum_i \hat w_i x_i, \qquad
C_{\rm b} = \sum_i \hat w_i (x_i-\bar x)(x_i-\bar x)^{\mathrm T}.
```

The [shear integration](../fisher_reference/mcmc_w0wa/shear/fisher/certified_accuracy/sampling_definition.txt)
uses two independently scrambled Sobol sequences of $`2^{18}`$ points
each: quasi-random sequences that cover the space more evenly than
random draws. The [checks](../fisher_reference/mcmc_w0wa/shear/fisher/certified_accuracy/sampling_checks.txt)
compare their effective sample sizes (the number of equally weighted
draws that would give the same noise), means, widths and normalization.
This calculation reuses the saved derivatives. It requires no additional
CAMB predictions.

**How the 25 points are chosen.** The test draws from a Gaussian
centered at the fiducial $`\theta_0`$ with covariance $`C_{\rm b}`$ and
checks the priors again. The covariance sets the scale, while the
fiducial stays fixed. It keeps 13 points inside the joint 68% region
and 12 between 68% and 95%. These regions are cuts on
$`x^{\mathrm T}C_{\rm b}^{-1}x`$ at the 68% and 95% quantiles of a
chi-squared distribution with one degree of freedom per varying
parameter. They describe the
Gaussian approximation. The quadratic-bias study includes each free
$`b_2`$ in that same matrix. Broad points come separately from the priors.

The [shear record](../fisher_reference/mcmc_w0wa/shear/bank_provenance.json)
shows how 56 proposals supplied 25 focused points. A saved table made
with the raw Fisher precision retains its original distance
$`x^{\mathrm T}F x`$ on replay.

## :interrobang: FAQ: What does each file do? <a name="test_files"></a>

**Table 33.** What each file of `tests/data_vector/` does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race-condition check). |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| [plot_test_points.py](plot_test_points.py) | Draw Figures 1 and 9 from the saved point tables. |
| [plot_nmodels_points.py](plot_nmodels_points.py) | Draw Figure 7 from the saved N-random-models point tables. |
| [update_readme_results.py](update_readme_results.py) | Redraw every figure and write every result table of this README from a run (section [Updating every figure and table of this README](#readme_update)). |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with the reference at focused and broad points; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| [generate_native_integration_figure.py](generate_native_integration_figure.py) | Redraw Figure 2 from the saved native-integration selection table. |
| [cost_diagnostic_table.py](cost_diagnostic_table.py) | Print Table 17 from the saved cost-diagnostic record. |
| [apply_selected_settings.py](apply_selected_settings.py) | Write the settings a run selected into the project yamls (`--from-report`), keeping the yaml comments. |
| [test_w0wa_accuracy.py](test_w0wa_accuracy.py) | Score the full MCMC settings against the reference at 25 focused and 25 broad w0wa points for shear and 3×2pt. |
| [score_w0wa_broad_baseline.py](score_w0wa_broad_baseline.py) | Score the ΛCDM MCMC settings on the same 25 broad w0wa points and compare them with the selected w0wa settings. |
| [score_w0wa_table1_post.py](score_w0wa_table1_post.py) | Score the Table 1 postprocessing setting as one setting at the w0wa points, against the stored finer reference. |
| [plot_lcdm_w0wa_space.py](plot_lcdm_w0wa_space.py) | Draw Figure 10 from the saved points and contours. |
| [plot_lcdm_w0wa_accuracy.py](plot_lcdm_w0wa_accuracy.py) | Draw Figure 11 from the saved records. |
| [plot_cosmolike_postprocessing.py](plot_cosmolike_postprocessing.py) | Draw the w0wa postprocessing scan of each probe from its saved record. |
| [accuracy_grid_scan.py](accuracy_grid_scan.py) | Refine one lookup-table grid at a time and select its MCMC and postprocessing settings (Tables 11 to 15). |
| [plot_accuracy_grid_scans.py](plot_accuracy_grid_scans.py) | Draw Figure 6 from the grid-scan records. |
| [test_grid_refinements.py](test_grid_refinements.py) | Check the node counts of `pk_z_refinement`, `pk_k_refinement`, `lensing_efficiency_refinement` and `fastpt_refinement` with `accuracyboost`, the refusal of invalid values and the return to the same prediction after a change. |
| [test_fastpt.py](test_fastpt.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and the Cocoa EE2 build with the unmodified EE2 code. |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_scale_cut_diagnostics.py](test_scale_cut_diagnostics.py) | Compute the response of the shear spectra to each matter-power scale and check its cumulative fraction. |
| [test_nonlimber.py](test_nonlimber.py) | Split each clustering spectrum at a wavenumber cut and check the retained angular bins. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [nonlimber_settings_scan.py](nonlimber_settings_scan.py) | Scan `lmax_nonlimber` and the early exits and select the MCMC and postprocessing non-Limber settings (Table 5). |
| [nonlimber_boost_scan.py](nonlimber_boost_scan.py) | Scan `nonlimber_accuracyboost` on the N-random-models points (Table 10). |
| [nonlimber_limber_scan.py](nonlimber_limber_scan.py) | Score Limber at every multipole for one observable at a time on the N-random-models points (Table 4). |
| [nonlimber_joint_refinement.py](nonlimber_joint_refinement.py) | Separate the cap and integration-level errors of the MCMC non-Limber setting (Tables 6 and 7). |
| [nonlimber_reference_convergence.py](nonlimber_reference_convergence.py) | Check the convergence of the non-Limber reference in the cap and the radial grid. |
| [nonlimber_bias.py](nonlimber_bias.py) | Bind the quadratic-bias clustering study to this project and plot its real-space windows. |
| [plot_nonlimber_points.py](plot_nonlimber_points.py) | Draw Figures 3 and 4 from the saved point tables. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [generate_photoz_convention_figure.py](generate_photoz_convention_figure.py) | Draw Figures 14 and 15: the photo-z reading conventions at the frozen fiducial. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_cache_transitions.py](test_cache_transitions.py) | Switch the angular binning, the baryon PCs or a FAST-PT table in one process; require the same prediction or a refusal that names the fix. |
| [test_emul2.py](test_emul2.py) | Check that no EMUL2 yaml can call CAMB and that the hybrid-emulator point tables hold 25 broad and 25 focused points inside the emulator box; run the frozen and hybrid emulator comparisons. |
| [test_fisher_noise.py](test_fisher_noise.py) | Check the shared Fisher-noise functions on a toy Fisher matrix. |

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a>

[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster: one node, 18 MPI ranks × 5 OpenMP
threads, 9 ranks per socket, because each rank's threads must sit on
one socket of a 94-usable-core node (47 per socket). It is not adapted
to run on several nodes. The script requests
the `high_priority` partition, `user_qos_timeifler` QoS and `timeifler`
account. You can override these defaults with `sbatch` options.

<a name="memory_estimate"></a>**Before you submit: check the memory.** The finest settings of the
tests allocate large tables in every MPI rank (the warning in
[Running the native integration check](#native_integration_running)).
`estimate_memory.py` (in CosmoLike's `shared_test_units/`) reads the project's test settings, without building a model or starting
MPI, and prints the largest table estimate per rank and the total for
each rank count you give, against the memory of the machine.

**Step :one:**: Print the memory estimate of each rank count.

```bash
python external_modules/code/cosmolike_core/shared_test_units/estimate_memory.py projects/lsst_y1 --ranks 1 4 10 18 --memory-gib 450
```

`--memory-gib 450` is the memory of one node of the UofA example. Inside
a Slurm job the script reads the job's memory itself; on a laptop, omit
the option and it reads the memory available at start. A rank count
marked `OVER BUDGET` does not fit: use fewer MPI ranks, more OpenMP
threads per rank and a longer time limit. The estimate covers the
largest projection tables only, so leave room for CAMB, Python and the
other stages. On a laptop, even one rank may not fit the finest
settings: run those steps on a cluster.

**With a batch job:**

**Step :one:**: Check the scripts and saved inputs. From the main
`Cocoa/` directory with Cocoa activated (`source start_cocoa.sh`):

```bash
source projects/lsst_y1/tests/data_vector/check_end_to_end.sh
```

**Step :two:**: Submit one job. It runs the four
[parts of the tests](#run_tests) in one folder; the first run builds
missing TATT summaries before drawing native integration points. Run
one of these alternatives.

With the saved Fisher references:

```bash
sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch
```

With the Fisher references and the FoM screens recomputed
(`--with-fisher`):

```bash
sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch --with-fisher
```

**On an interactive node:**

**Step :one:**: Allocate one node with the same layout.

```bash
salloc --nodes=1 --ntasks=18 --ntasks-per-node=18 --ntasks-per-socket=9 \
  --cpus-per-task=5 --exclusive --time=24:00:00
```

**Step :two:**: Set 18 MPI ranks, five OpenMP threads per rank and one
BLAS thread.

```bash
export COCOA_RANKS=18 OMP_NUM_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1
```

**Step :three:**: Start the run from `Cocoa/`.

```bash
source projects/lsst_y1/tests/data_vector/run_end_to_end.sh
```

The terminal shows each step and its result. The `STEP LOGS` line gives
the directory containing `<step>.log`: the launch commands, the MPI
bindings and the detailed output.

**What you get.** Results go to
`projects/lsst_y1/chains/data_vector_tests/<job id>/`, where
`summary.txt` lists every step with status and time. Resume an
interrupted run with `--resume`. The run computes with working copies
of the baseline yamls and lists, in `recommended_settings.tsv`, the
settings in which those copies end up differing; the apply and publish
commands, and `progress.txt`, are in the appendix section
[FAQ: What happens after a cluster run?](#hpc_details), and the update
of every figure and table of this README from the run in
[Updating every figure and table of this README](#readme_update).

## :interrobang: FAQ: What happens after a cluster run? <a name="hpc_details"></a>

In every command, replace `JOB_ID` with the ID that `sbatch` prints.

### Moving a run to a laptop

The run folder holds every record and figure, so a laptop can read the
results without the cluster.

**Step :one:**: On the cluster, from the activated `Cocoa/` folder,
pack the run folder. Run one of these alternatives. Keep the reference
store for publication, resuming or reuse by a later run; when none of
these is needed, the smaller archive leaves it out.

With the reference store:

```bash
tar -C projects/lsst_y1/chains/data_vector_tests -cJf lsst_y1_run_JOB_ID.tar.xz JOB_ID
```

Without the reference store:

```bash
tar -C projects/lsst_y1/chains/data_vector_tests --exclude='*/data_vector/references' -cJf lsst_y1_run_JOB_ID.tar.xz JOB_ID
```

**Step :two:**: Print the checksum of the archive.

```bash
sha256sum lsst_y1_run_JOB_ID.tar.xz
```

**Step :three:**: On the laptop, from the activated `Cocoa/` folder, copy
the archive (`HOST` is the cluster login and `PATH_TO_COCOA` its
`Cocoa/` folder).

```bash
rsync -avP HOST:PATH_TO_COCOA/lsst_y1_run_JOB_ID.tar.xz .
```

**Step :four:**: Check that the checksum matches the one printed in
Step :two:.

```bash
shasum -a 256 lsst_y1_run_JOB_ID.tar.xz
```

**Step :five:**: Unpack it.

```bash
mkdir -p projects/lsst_y1/chains/data_vector_tests
```

```bash
tar -C projects/lsst_y1/chains/data_vector_tests -xJf lsst_y1_run_JOB_ID.tar.xz
```

The run is then at `projects/lsst_y1/chains/data_vector_tests/JOB_ID/`, where
the commands below read it. Git does not track `chains/`.

### Applying a report after the run

The run changes no yaml: its `recommended_settings.tsv` lists the
settings the run selected. The command below writes them into the
project's yamls: into an example yaml that states the setting, else
into the likelihood yaml (`likelihood/*.yaml`) that holds its default,
and into the w0wa MCMC examples. It never writes `tests/baseline_yamls/`.
Run it only if you decide to adopt the selection.

**Step :one:**: Write the selected settings into the project yamls.

```bash
python projects/lsst_y1/tests/data_vector/apply_selected_settings.py --from-report projects/lsst_y1/chains/data_vector_tests/JOB_ID/recommended_settings.tsv --change-log projects/lsst_y1/chains/data_vector_tests/JOB_ID/yaml_changes.tsv
```

**Step :two:**: Review the yaml changes with `git diff` before you
commit them.

If a yaml changed after the run, the command leaves that yaml as it is,
prints the key's value in the file, in the run and in the report, and
exits with status 1. Apply that line of `recommended_settings.tsv` by
hand.

### Publishing a run's records (developers) <a name="publish_run"></a>

The published records under `tests/` change only when a developer
publishes a run.

**Step :one:**: Publish the run.

```bash
source projects/lsst_y1/tests/data_vector/publish_run.sh projects/lsst_y1/chains/data_vector_tests/JOB_ID
```

The script:

- copies the run's records, figures and new reference-store entries
  into `tests/`;
- copies the text records of the hybrid-emulator test (`e5_<probe>/` of
  the run folder) and of the FoM screens (`fom_<probe>/`) into their
  published folders;
- copies the run's working yamls into `tests/baseline_yamls/`;
- lists the changed files.

**Step :two:**: Review the changed files with `git diff` before you
commit them.

### How the run works <a name="how-the-run-works"></a>

**Before the run.** [check_end_to_end.sh](check_end_to_end.sh) checks
that the scripts parse and answer `--help`, runs the steps that have a
no-model mode and redraws the committed figures (CAMB runs only for the
quadratic-bias sample cuts). It prints the number of failed checks.

**Settings.** `COCOA_RANKS`, `OMP_NUM_THREADS`, `COCOA_RUN_NAME` and
`LAST_STAGE`; the header of [run_end_to_end.sh](run_end_to_end.sh)
explains them and the options.

**Resuming a run.** `--resume RUN_FOLDER` runs the unfinished steps in
order; the worker preflight runs at every start, since a resume can sit
on a new allocation. To rerun a finished step:

1. Set its `1` to `0` in `progress.txt`, or delete its lines.
2. If the step crashed, delete the output folder it left.
3. Source `run_end_to_end.sh --resume RUN_FOLDER` again.

**When the run stops.**

- A failed setup step (one whose output later steps read, such as the
  run's yaml copies) stops the run.
- A failed test is recorded in `summary.txt`; the run continues.

**What the run writes.** Everything goes into the run folder
`chains/data_vector_tests/<run>/`; Table 34 lists its bookkeeping
files, and the sections that use the other files describe them.

**Table 34.** The bookkeeping files of a run folder.

| File | What it holds |
| --- | --- |
| `summary.txt` | the commits of each start, then one line per step: stage, name, status, seconds |
| `progress.txt` | `<step> 1` (finished) or `<step> 0` lines; the last line of a step is its state |
| `logs/<step>.log` | the output of each step |

**Notes.** The scripts read the yaml copies and records from the run
folder, never from the repository: `git status` stays clean after the
run. Never start two runs of the same project at the same time. The
SLURM log file name contains the job ID.

### Updating every figure and table of this README <a name="readme_update"></a>

No result number of this README is typed by hand, except Table 9
(Step :two: below). Each result table follows a
line `<!-- results: KEY -->` (invisible on GitHub) and is written from a
run's records by
[update_readme_results.py](update_readme_results.py); each figure is
redrawn from the same records by its producer. The text explains how to
read each table and repeats none of its numbers, so it stays correct
when a new run changes the tables. One command does the whole update,
from the run's tar or from its extracted folder.

**Step :one:**: Write every table and figure of the run into one
folder.

```bash
python projects/lsst_y1/tests/data_vector/update_readme_results.py --run lsst_y1_run_JOB_ID.tar.xz
```

A tar is extracted into `projects/lsst_y1/chains/data_vector_tests/JOB_ID/`
(a folder there is used as it is). The output goes to
`projects/lsst_y1/chains/readme_results/JOB_ID/`:

- `README_results.md`: every table under its key, ready to paste over
  the table that follows the same key in this README;
- `figures/` and `w0wa_accuracy/`: every figure, under the path this
  README uses.

The terminal lists each figure as redrawn, copied from the run (the
photo-z figures and the hybrid-emulator figures, which need a model or
come from the run's `e5_<probe>/` folders) or `FAILED`, and each table it
could not write, with the record it misses. It exits with status 1 if
anything failed.

**Step :two:**: Install the tables and figures.

```bash
python projects/lsst_y1/tests/data_vector/update_readme_results.py --run projects/lsst_y1/chains/data_vector_tests/JOB_ID --install
```

It replaces the table after each marker of this README and copies the
figures into `tests/data_vector/`. Review the change with `git diff`
and commit it with the records of
[Publishing a run's records](#publish_run). One table is still written
by hand: Table 9 (the radial endpoint checks), because the run logs its
pytest steps without the per-test lines the table needs; take it from
the test output of [Running the non-Limber checks](#nonlimber_running).

### What the job does not compute

- The bounded Fisher contour calibrations that define the
  Fisher-focused region of the hybrid-emulator test, unless
  `--with-fisher` runs `tests/fisher_region.py compute`
  before the focused draws (see the section
  [Regenerating the saved Fisher calibration](#fisher_reference_regeneration)).
- The Fisher matrix of the quadratic-bias study, unless `--with-fisher`
  is given; without it the run draws the study's
  points from the published Fisher matrix.
- The refreeze of the frozen snapshot (see the section
  [FAQ: How can maintainers refresh the snapshot?](#refreeze)).

## :interrobang: FAQ: What are the stored references and receipts? <a name="reference_store"></a>

The accuracy scans compare each candidate setting with a much stricter
reference calculation, and that reference takes most of their run time,
so computed references are stored and reused.

**What is stored.** `tests/data_vector/references/` keeps the reference
vectors in Git LFS, with a plain-text `manifest.json` that lists each
entry's setting, points and checksums. An entry's key holds the
likelihood and step, the resolved numerical settings, the ordered
parameter points and the model physics; a change to any of these means
a new prediction. A stored entry whose file is only a Git LFS pointer
is computed again.

The w0wa selection stores three references per probe, and its CosmoLike
postprocessing scan two more (Table 35).

**Table 35.** The stored references of the w0wa checks, per probe.

| Entry | Points | Role |
| --- | --- | --- |
| `high` | 25 focused | stability reference: stricter than every candidate |
| `finer` | 25 focused | scoring reference (raises the k range, the integration levels and CAMB once more); every candidate is scored against it |
| `broad_finer` | 25 broad | the `finer` setting at the broad points |
| `post_reference`, `post_finer` | 25 broad | the two references of the CosmoLike postprocessing scan |

**When a stored reference is reused.**

- A scan looks in the current run and the published store for an entry
  with a matching key.
- For a missing w0wa reference, the tests also search earlier runs
  under this project's `chains/data_vector_tests/`: the earlier step
  must have finished successfully, with matching computation sources,
  key, stored numbers and checksums. Keep the earlier run folder intact
  until the new run has saved its copy.
- A source change is an edit of the CosmoLike C code, the project
  interface, CAMB, Cobaya or the data files. After one, a scan with a
  one-row check recomputes the stored point with the largest signal. It
  reuses the entry when the two rows agree to
  $`\Delta\chi^2 < 10^{-4}`$; otherwise it computes the whole reference
  again. A passed check is
  recorded, so the next run reuses the entry at no cost. The check
  covers one parameter point: a change that is small there but larger
  at another stored point goes unnoticed.
- Each scan's record lists the entries it used and whether it reused
  them. Any change the key cannot see is the user's responsibility;
  Table 36 sorts the usual changes.

The comparison schedules the focused and broad predictions together
over the MPI ranks, and trials that differ only in the per-probe
integration multipliers can reuse CAMB; neither changes which setting
is selected.

**How to force a recompute.** Pass `--recompute-references` to a scan,
to `run_end_to_end.sh` or to `run_uofa.sbatch`. The recompute is all or
nothing: every stored reference is computed again. With `--resume` it
acts only on the steps that still run, so a full recompute needs a new
run folder. A run writes new entries into its own store
(`tests/data_vector/references/` of the run folder), and
`publish_run.sh` copies them into the committed store.

**Table 36.** What a change does to the stored references.

| Computed again (the key changes) | Checked on one row, then reused or computed again (the sources change) | Needs `--recompute-references` (nothing sees it) | No recompute needed |
| --- | --- | --- | --- |
| A physics setting: HMCode version, $`N_{\rm eff}`$, dark-energy model | An edit of the CosmoLike C code or the project interface | A rebuild with another compiler or other library versions | An edit of a test or plot script |
| A reference setting of a scan | An update of CAMB or Cobaya | Any other change outside the key and the sources that can move the numbers | An edit of a README, comment or notebook |
| A new sample (a focused or broad table) | New data files (redshift distributions) | | A comment in a yaml file |
| A new covariance, scale cuts or masks (the precision matrix changes) | | | A selection rule or threshold (candidates are always computed again) |
| | | | A file of another project |

A reused vector is not always bit-identical to a new calculation, but
the difference stays far below every test limit. This command
re-evaluates the first point of one stored reference and prints the
difference as a $`\Delta\chi^2`$.

**Step :one:**: Re-evaluate the first point of one stored reference.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --check-reference-store
```

**Receipts.** A receipt is a small file, `receipt.json`, that some
steps write next to their records: the checksums of the code, settings,
points and inputs the result was computed from, so a published result
says what it was computed from.

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared checks (the CosmoLike core README, section "Frozen references and the race check")
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a fully resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples. Table 37 lists the saved files.

**Table 37.** Saved files of the snapshot.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Reference vectors and precision for the 50 broad and held points and the 25 focused points of the section [Limited N-random-models check in ΛCDM](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the four example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_lsst_y1.dataset`,
a synthetic data vector generated when the snapshot was made
(the CosmoLike core README section
"Frozen references and the race check"
explains why).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The file
`frozen/reference_chi2.json` also records when the references were
generated.

From the activated Cocoa directory of the section
[Running the tests](#run_tests):

**Step :one:**: Rebuild the snapshot.

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant and
rewrites the manifest. It does not write the
baryonic-feedback vectors of `test_matter_power.py`.

The command keeps the stored vectors of the section
[Limited N-random-models check in ΛCDM](#nmodels_check). Regenerate the
two reference archives (the section
[Running the N-random-models check](#nmodels_running)) when their
settings or input coordinates change. The hybrid-emulator comparison reads its
benchmark and joint point tables from the separate
`tests/fisher_reference/` directories.

**Step :two:**: Write the baryonic-feedback vectors.

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.

## :interrobang: FAQ: Where does the N-random-models check read its settings? <a name="nmodels_settings"></a>

The check compares two predictions at each of its points, and each
reads its settings from a different place.

- **The MCMC prediction** reads the baseline copy of the Evaluate YAML,
  [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml).
  In a run of `run_end_to_end.sh`, it reads the run's working copy
  instead.
- **The reference** uses the raised settings of Table 16. The
  CosmoLike values are set in
  [the project test settings](../cocoa_test_utils.py); the CAMB values
  by the shared high-accuracy CAMB settings. Keep both equal to Table 16,
  which quotes them.

Who changes them:

- Only a reviewed developer commit changes the baseline copy. The
  section [Summary of recommended settings](#recommended_settings)
  lists its settings.
- A deliberate change of those settings also requires refreshing the
  fiducial snapshot (the appendix section
  [FAQ: How can maintainers refresh the snapshot?](#refreeze)).

What to check in the output:

- The run prints the settings each prediction resolved. The CAMB
  transfer limits are a quick check: the requested and effective
  limits are 10 and 10 Mpc⁻¹ at the MCMC settings, and the reference
  generator prints 50 and 120 Mpc⁻¹ at the reference settings.
- The test checks the resolved MCMC and reference configurations, the
  input coordinates, the recorded checksums of the saved files and the
  masked precision. If one of them does not match, the test stops:
  inspect the changed input before regenerating references.

## :interrobang: FAQ: Why do galaxy nodes cost more than shear nodes? <a name="node_cost"></a>

This FAQ counts the cost of the Limber integrals. In the Limber
approximation, CosmoLike computes an angular power spectrum as an
integral over the scale factor $`a`$ that it evaluates with
Gauss–Legendre nodes $`a_p`$ and weights $`w_p`$. These Limber integrals
give cosmic shear at every multipole; galaxy clustering and
galaxy–galaxy lensing use them above `lmax_nonlimber` and in the Limber
terms of FKEM.

CosmoLike measures distances in units of $`c/H_0`$. For two source bins
$`i`$ and $`j`$, cosmic shear ($`\kappa\kappa`$, from the lensing
convergence $`\kappa`$ of each source bin) is

```math
C^{\kappa\kappa}_{ij}(\ell) = \int da\,\frac{d\chi/da}{\chi^2}\,
W_i(a)\,W_j(a)\,P\!\left(\frac{\ell+1/2}{\chi(a)},\,a\right)
\approx \sum_p w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

where $`\ell`$ is the multipole, $`\chi(a)`$ the comoving distance,
$`d\chi/da`$ its derivative taken as a positive number
($`1/(a^2 H/H_0)`$ in these units), $`W_i`$ the lensing weight of source
bin $`i`$ and $`P`$ the nonlinear matter power spectrum at wavenumber
$`k = (\ell+1/2)/\chi(a)`$. The integral runs over the scale factors
where both weights are nonzero. At each node the code computes $`\chi`$, $`d\chi/da`$ and the growth factor once, then
reads $`P`$ at every multipole in one batched table read, which is the
expensive step.

Cosmic shear places one set of nodes over the whole source redshift
range, and every pair of source bins uses it. In the sum above, only
$`W_i(a_p)\,W_j(a_p)`$ changes from pair to pair, and the code stores
these weights once per bin and node. The 15 pairs of the five source
bins therefore reuse the same $`P`$ reads and add only a product and a
sum each.

Galaxy–galaxy lensing ($`g\kappa`$) between lens bin $`i`$ and source
bin $`j`$, and galaxy clustering ($`gg`$) of lens bin $`i`$, have the same
form,

```math
C^{g\kappa}_{ij}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W^g_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
\qquad
C^{gg}_{ii}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
\left[W^g_i(a_p)\right]^2 P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

with the galaxy weight $`W^g_i`$ of lens bin $`i`$, but the sum runs over
nodes $`p \in i`$ placed inside that lens bin's narrow redshift range.
Each lens bin has its own nodes, at its own redshifts, so the code reads
$`P`$ again for every lens bin.

The galaxy weight of lens bin $`i`$ has two terms:

```math
W^g_i(a) = b_i\,W^{\rm gal}_i(a) + b^{\rm mag}_i\,W^{\mu}_i(a),
\qquad
W^{\rm gal}_i = n_i\big(z(a)\big)\,\frac{dz}{d\chi},
\qquad
W^{\mu}_i = \frac{3}{2}\,\Omega_m\,\frac{\chi(a)}{a}\,g_i(a).
```

Here $`b_i`$ is the linear galaxy bias of lens bin $`i`$, $`b^{\rm mag}_i`$
its magnification coefficient, $`n_i(z)`$ its normalized redshift
distribution and $`g_i(a)`$ the lensing efficiency of the lens sample of
bin $`i`$. Because distances are in units of $`c/H_0`$, the factor
$`(H_0/c)^2`$ of $`W^{\mu}_i`$ equals 1 and $`dz/d\chi = H(z)/H_0`$.

The first term, the galaxies themselves, is nonzero only inside the
bin's n(z) range, $`a_{\min,i} \le a \le a_{n(z),i}`$. The second,
magnification, uses $`g_i`$: the matter in front of the bin bends the
light of its galaxies, so the term is nonzero all the way from the bin
to the observer.

When $`b^{\rm mag}_i \neq 0`$, the integration range therefore widens
to the near edge of the source sample,
$`a_{\max} = 1/(1 + z_{\min,\rm source})`$. Let $`N`$ be the number of
nodes of one Gauss–Legendre rule at the chosen level and multiplier.
One rule spread over that whole range would put only a small fraction
of its nodes inside the narrow n(z) range, where the first term lives.
The code therefore uses two panels, a full rule on
$`[a_{\min,i},\, a_{n(z),i}]`$ and a second full rule on
$`[a_{n(z),i},\, a_{\max}]`$: $`2N`$ nodes instead of $`N`$.

LSST Y1's examples set the magnification coefficients to zero, so
every lens bin has one panel.

At level 0 with unit multipliers, the number of power-spectrum reads
per multipole is:

- cosmic shear: 96 nodes, read once: **96**;
- galaxy–galaxy lensing: 64 nodes in each of the five lens bins: **320**;
- galaxy clustering: 128 nodes in each of the five lens bins: **640**.

Doubling the shear multiplier adds 96 reads; doubling the
galaxy–galaxy lensing multiplier adds 320. That is why the scan of
integration settings (the section
[Finding the MCMC and postprocessing integration settings](#native_setting_scan))
counts galaxy nodes first.
