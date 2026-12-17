# Data-vector and likelihood tests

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

### Common questions

18. [Appendices about the terms and the run](#appendix_run)
    1. [FAQ: What do the survey terms mean?](#terms)
    2. [FAQ: What does each file do?](#test_files)
    3. [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
19. [Appendices about the stored inputs](#appendix_inputs)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: Where does the N-random-models check read its settings?](#nmodels_settings)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project,
and look for a few types of bugs. Many of them are shared: the same test
code runs in several CosmoLike projects, and only the project's
examples, data and settings change. Two pages of Cosmolike Core explain
the shared checks once, and this guide names them in words:

- the Cosmolike Core README, section "The shared data-vector checks",
  says what each shared check tests;
- the shared test units README of Cosmolike Core explains the method of
  the accuracy checks, the run of the tests and every command that
  differs across projects only by the project name.

This guide gives the LSST Y1 survey facts, settings, results and
figures, and the commands that differ. The tests fall into four
categories:

1. **Numerical accuracy.** Finding numerical settings accurate enough
   for computing the data vector. The checks score candidate settings
   at the fiducial point of each example, at *focused points* drawn
   from a Fisher forecast, which select the MCMC settings, and at *broad
   points* drawn from the priors, which select the postprocessing
   (*post*) settings. The shared test units README of Cosmolike Core,
   section "Test points and the selection rule", defines the points and
   the rule.
2. **Emulators.** The *EMUL2* emulator pipeline is compared with CAMB.
   The pipeline is hybrid because it emulates only the CAMB output while
   CosmoLike still computes the projections.
3. **General checks.** These checks must never fail, otherwise any
   production result is compromised: the likelihood reads its inputs
   correctly; a change of a parameter or a setting updates the
   prediction; CFASTPT agrees with the original Python FAST-PT code; and
   the prediction at a point stays the same after other cosmologies,
   which a race condition or leftover cache state would break.
4. **Sensitivity to physics choices.** The category measures how the
   likelihood changes between HMCode2020 and EuclidEmulator2 for the
   nonlinear matter power spectrum.

**The LSST Y1 points.** LSST Y1 has five source bins and five lens
bins. Every focused and broad point satisfies three bounds:

- $`\Omega_b h^2 < 0.035`$;
- $`0.6 \le \sigma_8 \le 1`$;
- $`\big(10^9 A_s/2.1\big) \,\max_{i=1,\dots,5}\big(b_1^{(i)}/b_{1,\rm fid}^{(i)}\big)^2 \le 8`$.

Here $`A_s`$ is the amplitude of the primordial scalar power spectrum
(fiducial $`10^9 A_s = 2.1`$), $`\sigma_8`$ the present-day amplitude
of the matter fluctuations on $`8\,h^{-1}\,\mathrm{Mpc}`$,
$`b_1^{(i)}`$ the linear galaxy bias of lens bin $`i`$ and
$`b_{1,\rm fid}^{(i)}`$ its fiducial value. The held draws keep
$`\Omega_m`$, $`A_s`$ and $`b_1^{(1)}, \dots, b_1^{(5)}`$ at the
fiducial; they vary $`H_0`$, $`\Omega_b`$, $`n_s`$, the NLA parameters
$`A_1^1`$ and $`A_1^2`$ and the parameters with Gaussian priors. The
TATT variants of the point-set tests draw their own points; the focused
ones come from a TATT Fisher matrix.

The appendix section [FAQ: What do the survey terms mean?](#terms)
defines the LSST Y1 bins, probes and likelihoods.

## Test input and output <a name="test_io"></a>

Every output of the tests goes below the project's `chains/` folder,
`projects/lsst_y1/chains/`, which the repository does not track. This
guide writes output paths from `chains/` on, for example
`chains/native_integration/`; commands keep the full path, because they
run from `Cocoa/`. The tests read the baseline copies of the examples in
`tests/baseline_yamls/`, and a test run writes only into its own run
folder, `chains/data_vector_tests/<run>/` (the shared test units README
of Cosmolike Core, section "Running a project's data-vector tests").

To check that their own w0wa MCMC examples use the selected settings,
users pass each example to `test_w0wa_accuracy.py --validate-production`
with `--yaml`.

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
`tests/frozen/`; a $`\chi^2`$ check fails only when the $`\chi^2`$
moves from its frozen value by 0.2 or more. The Cosmolike Core README,
section "Frozen references and the race check", explains them. In LSST
Y1 they are:

- the $`\chi^2`$ checks of `test_examples.py`, `test_fastpt.py` and
  `test_emul2.py`, at the snapshot's fixed points;
- the N-random-models check, which compares its predictions with the
  reference vectors stored in the snapshot.

The basic regression checks of `test_examples.py` use three
configurations of the snapshot, each one fixed parameter point with the
likelihood and settings of a baseline example:

1. cosmic shear (`EXAMPLE_EVALUATE1.yaml`)
2. 3×2pt (`EXAMPLE_EVALUATE2.yaml`)
3. 2×2pt (the same 3×2pt example, evaluated with the 2×2pt likelihood).

Each configuration runs the frozen-reference check and the
race-condition (OpenMP threading) check, with NLA and with TATT. The
appendix section [FAQ: What does this project's snapshot hold?](#frozen_copy)
lists the files.

## How accurate is accurate enough <a name="accuracy_rule"></a>

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested data vector minus the reference
prediction, on the data vector rows that the scale-cut mask keeps.
$`C`$ is the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point: the MCMC settings at the
fiducial and the focused points, the post settings at the broad points.

A numerical error grows at parameter values far from the fiducial,
where the signal is larger while the covariance stays at its fiducial
value, and where more of the signal comes from small scales. The shared
test units README of Cosmolike Core, section "Reading a prediction
comparison", gives the origin of the limit, the DES Y3 model-validation
rules, and these reasons in full.

## Summary of recommended settings <a name="recommended_settings"></a>

Table 1 lists the settings that change between the MCMC and the
post runs, with one post column for ΛCDM chains and
one for w0waCDM chains, and the setting of the Fisher derivatives, which
the [FoM convergence check](#fom-convergence) selects (Table 24). The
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
- The 3×2pt ΛCDM ratios come from the timed call of Table 18. The shear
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
transition test (Table 6). The cost diagnostic (Table 18) finds that at
the worst broad point the integration change alone brings
$`\Delta\chi^2`$ below 0.2, so the CAMB, k-range, `lmax` and
`accuracyboost` settings stay at their MCMC values, and the time stays
close to the MCMC time (Table 18). Each change passes in its own check;
the column as a whole is not scored as one setting.

**The w0waCDM post columns.** The CosmoLike keys come from
the native integration check in w0waCDM (Table 19); the CAMB keys and
`kmax_boltzmann` from the last candidate (all raised) of the limited
N-random-models check in w0waCDM (Table 20). Each column is scored as one setting at
the broad w0wa points against the reference of Table 20. The
w0waCDM column is at least as strict, key by key, as the ΛCDM one, so
it also serves ΛCDM chains, at a higher cost.
[Producer](score_w0wa_table1_post.py) ·
[Cosmic shear record](w0wa_accuracy/shear/table1_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/table1_postprocessing.txt)

# Running the tests <a name="run_tests"></a>

One script, [run_end_to_end.sh](run_end_to_end.sh), runs every check of
this guide in a fixed order and writes all its results into one run
folder. Each section's "Running" subsection gives the commands of its
own steps, for a user who wants to rerun one part by hand. Run the
commands of the shared test units README of Cosmolike Core, section
"Running the end-to-end tests", with `COCOA_PROJECT=lsst_y1`. Table 32
of the appendix section [FAQ: What does each file do?](#test_files)
lists what each file of this folder does. On a cluster, the appendix
section [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)
submits the run as one Slurm job.

**The order of the scripts.** The shared test units README of Cosmolike
Core, FAQ "What does the end-to-end run do?", describes the stages. In
LSST Y1 they run these scripts:

- **Stage 0, checks**: `generate_frozen_reference.py`, the shared unit
  tests and the w0wa replays of `test_w0wa_accuracy.py`.
- **Stage 1, samples**: `fisher_region.py` and
  `generate_frozen_reference.py` (the section
  [Cosmologies and nuisance parameters](#native_integration_points)).
- **Stage 2, selections**, in this order:
  1. the non-Limber MCMC setting (`nonlimber_settings_scan.py`);
  2. the native integration (`test_accuracy.py`);
  3. the non-Limber postprocessing setting (`nonlimber_settings_scan.py` again);
  4. Limber at every multipole (`nonlimber_limber_scan.py`);
  5. the radial grid density (`nonlimber_boost_scan.py`);
  6. the galaxy-bias engines (`test_nonlimber.py`);
  7. the grid checks (`accuracy_grid_scan.py`);
  8. the joint refinement of `lmax_nonlimber` and the integration level
     (`nonlimber_joint_refinement.py`).
- **Stage 3, fiducial checks**: pytest of this folder,
  `generate_photoz_convention_figure.py`,
  `test_scale_cut_diagnostics.py` and `test_matter_power.py`.
- **Stage 4**: the [N-random-models check](#nmodels_check)
  (`generate_frozen_reference.py`, `test_accuracy.py`).
- **Stage 5**: the [postprocessing cost diagnostic](#accuracy_cost)
  (`test_accuracy.py`, `cost_diagnostic_table.py`).
- **Stage 6**: [ΛCDM against w0waCDM](#numerical_accuracy_w0wa), the
  CosmoLike postprocessing and the w0waCDM columns of Table 1
  (`test_w0wa_accuracy.py`, `score_w0wa_broad_baseline.py`,
  `score_w0wa_table1_post.py`).
- **Stage 7**: the [hybrid-emulator test](#hybrid-emulator-accuracy-test)
  (`compare_emulator_camb.py`).
- **Stage 8**: the [FoM convergence](#fom-convergence) screens, only with
  `--with-fisher` (`check_fom_convergence.py`).
- **Stage 9**: the figures (the `plot_*.py` scripts).

## Running only the pytest checks <a name="run_pytest"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running only the pytest checks", with `COCOA_PROJECT=lsst_y1`.
The scans of stages 2, 5 and 6 are scripts, not pytest tests, so pytest
selects no setting.

# Numerical accuracy in ΛCDM <a name="numerical_accuracy"></a>

The checks of this group measure the numerical accuracy of the
project's settings: each compares a prediction at candidate settings
with a much more accurate reference and scores the difference. The
shared test units README of Cosmolike Core, section "The survey
accuracy checks", explains their method; this group gives the LSST Y1
settings and results.

**How the checks build on one another**

1. Test line-of-sight integration settings (section [Native integration accuracy in ΛCDM](#native_integration_accuracy)).
2. Test non-Limber settings (section [The non-Limber checks in ΛCDM](#nonlimber_checks)).
3. Test the lookup-table grids one at a time (section [Grid checks in ΛCDM](#grid_checks)).
4. Test several non-line-of-sight-integration related settings together (section [Limited N-random-models check in ΛCDM](#nmodels_check)).

The section [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
repeats the first and the last of these checks with $`w_0`$ and $`w_a`$
free.

## Native integration accuracy in ΛCDM <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight that CosmoLike computes as a weighted sum at a finite number
of fixed Gauss–Legendre nodes in comoving distance. This section tests
only these integrations. The key `integration_accuracy` sets the global
integration level, and one key per observable multiplies its node
count: `integration_accuracy_ss` (cosmic shear), `integration_accuracy_gs`
(galaxy–galaxy lensing) and `integration_accuracy_gg` (galaxy
clustering). The shared test units README of Cosmolike Core, section
"Native integration accuracy", explains the node counts.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. They use the MCMC settings of the baseline copies.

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

The focused and broad draws vary the cosmology and the nuisance
parameters together, and every candidate integration setting is
evaluated at the same points.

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

The focused points come from the Fisher region cut to the priors (the
shared test units README of Cosmolike Core, FAQ "How do the priors
shape the focused points?"). For cosmic shear, the
[sampling definition](../fisher_reference/mcmc_w0wa/shear/fisher/certified_accuracy/sampling_definition.txt),
its [checks](../fisher_reference/mcmc_w0wa/shear/fisher/certified_accuracy/sampling_checks.txt)
and the [point record](../fisher_reference/mcmc_w0wa/shear/bank_provenance.json)
record how the points were drawn.

### Finding the MCMC and Post integration settings <a name="native_setting_scan"></a>

The scan orders the candidates by their number of integration nodes,
galaxy nodes first, and selects with the rule of the shared test units
README of Cosmolike Core, section "Test points and the selection rule".
The LSST Y1 examples set the magnification coefficients to zero, so
every lens bin integrates over one panel. At level 0 with unit
multipliers, one multipole then reads the power spectrum at 96
cosmic-shear nodes once, at 64 galaxy–galaxy lensing nodes in each of
the five lens bins (320 reads) and at 128 clustering nodes in each lens
bin (640 reads). The shared FAQ "Why do galaxy nodes cost more than
shear nodes?" explains the count.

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

### Running the native integration check <a name="native_integration_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the native integration check", with
`COCOA_PROJECT=lsst_y1`. The reference settings need far more memory
than the MCMC settings: check the memory before a long run (the
appendix section [FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy)).
The steps below redraw Figure 2.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The redraw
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

**Step :two:**: Redraw Figure 2 from a saved selection table,
`native_integration_selection.txt`. The shared steps write it to
`chains/native_integration`; an end-to-end run writes it to
`chains/data_vector_tests/JOB_ID/tests/data_vector/figures` (replace the
folder in the command below).

```bash
python projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \
  projects/lsst_y1/chains/native_integration
```

The figure and a copy of its table go to
`chains/generate_native_integration_figure/`. Without an argument, the
script draws the committed table in `figures/`.

## The non-Limber checks in ΛCDM <a name="nonlimber_checks"></a>

At low multipoles CosmoLike replaces the Limber approximation of
galaxy–galaxy lensing and galaxy clustering by a non-Limber
calculation, FKEM, which projects the linear part of the power spectrum
exactly and adds the rest in Limber. Two criteria decide where each
spectrum switches from FKEM to Limber: `lmax_nonlimber`, written
$`\ell_{\max,\rm NL}`$ in equations, and the early exits. The shared
test units README of Cosmolike Core, section "The non-Limber checks",
gives the equations and the method of each test.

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

### Recommended non-Limber settings <a name="nonlimber_recommended"></a>

Table 3 lists the selected non-Limber settings. Each check keeps the
settings it does not vary at their MCMC values, except the
quadratic-bias study and the endpoint test, which run with their own
non-Limber settings; the study also computes the Fisher matrix of its
point draw at a raised `accuracyboost` and `integration_accuracy`.
Table 4 lists every setting these two checks change.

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

<!-- results: nonlimber_check_settings -->
**Table 4.** The settings of the quadratic-bias study and of the
endpoint test, one row per combination of settings: the study's Fisher
configuration, the engines it compares at each cap, its radial stage,
then the endpoint sequence checks. A setting a row does not name keeps
the value of the example the check starts from: the run's working
3×2pt example for the study, the frozen 3×2pt example for the endpoint
test.

| Check | Run | Settings of the run |
| --- | --- | --- |
| Quadratic-bias study | Fisher matrix of the point draw, FKEM | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 0, `accuracyboost` 2, `integration_accuracy` 4 |
| Quadratic-bias study | comparison, FKEM | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 0 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 5 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 16 |
| Quadratic-bias study | comparison, FKEM | `lmax_nonlimber` 225, `nonlimber_lowrank_lmax` 225, both early exits off, `nonlimber_lowrank_gg` 0 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 225, `nonlimber_lowrank_lmax` 225, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 5 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 225, `nonlimber_lowrank_lmax` 225, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 16 |
| Quadratic-bias study | comparison, FKEM | `lmax_nonlimber` 600, `nonlimber_lowrank_lmax` 600, both early exits off, `nonlimber_lowrank_gg` 0 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 600, `nonlimber_lowrank_lmax` 600, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 5 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 600, `nonlimber_lowrank_lmax` 600, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 16 |
| Quadratic-bias study | comparison, FKEM | `lmax_nonlimber` 800, `nonlimber_lowrank_lmax` 800, both early exits off, `nonlimber_lowrank_gg` 0 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 800, `nonlimber_lowrank_lmax` 800, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 5 |
| Quadratic-bias study | comparison, low-rank SVD | `lmax_nonlimber` 800, `nonlimber_lowrank_lmax` 800, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 16 |
| Quadratic-bias study | radial stage, FKEM | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 0, `nonlimber_accuracyboost` 1 |
| Quadratic-bias study | radial stage, low-rank SVD | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 16, `nonlimber_accuracyboost` 1 |
| Quadratic-bias study | radial stage, FKEM | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 0, `nonlimber_accuracyboost` 2 |
| Quadratic-bias study | radial stage, low-rank SVD | `lmax_nonlimber` 250, `nonlimber_lowrank_lmax` 250, both early exits off, `nonlimber_lowrank_gg` 1, `nonlimber_lowrank_rank` 16, `nonlimber_accuracyboost` 2 |
| Endpoint test | sequence check, FKEM | `adopt_limber_gg` 0, `nonlimber_lowrank_lmax` 200, `lmax_nonlimber` 200, both early exits off, `adopt_limber_gs` 0, `nonlimber_lowrank_gg` 0, `nonlimber_zmax` 4, then 5, 4.5, 4 in turn |
| Endpoint test | sequence check, low-rank SVD | `adopt_limber_gg` 0, `nonlimber_lowrank_rank` 5, `nonlimber_lowrank_lmax` 200, `lmax_nonlimber` 200, both early exits off, `adopt_limber_gs` 0, `nonlimber_lowrank_gg` 1, `nonlimber_zmax` 4, then 5, 4.5, 4 in turn |

**How to read Table 4.** The study computes the Fisher matrix of its
point draw, and the derivative steps before it, with the first row. It
compares the engines at its main cap, the `lmax_nonlimber` of its first
rows, and at each other cap of Table 9. Its radial stage evaluates FKEM
and the largest-rank SVD at its two worst points, with the example's
radial grid and with a finer one. Its other stages, such as the
clustering windows, reuse combinations of these rows.

The endpoint rows are the sequence checks of Table 10, each run with NLA
and with TATT. The check that the endpoint changes the prediction runs
FKEM at the settings of the frozen 3×2pt example except the endpoint;
the other endpoint checks compute no prediction.

### Limber at every multipole <a name="nonlimber_fiducial"></a>

This check decides whether MCMC and postprocessing need the non-Limber
calculation for galaxy–galaxy lensing (`adopt_limber_gs`) and galaxy
clustering (`adopt_limber_gg`); cosmic shear always uses Limber. At the
focused, broad and held 3×2pt points of the section
[Cosmologies and nuisance parameters](#nonlimber_tolerance_points), it
replaces the non-Limber calculation of one observable by Limber at
every multipole and scores the change. A single point at or above 0.2
keeps the non-Limber calculation on; the shared test units README of
Cosmolike Core, section "Limber at every multipole", gives the decision
rule.

<!-- results: limber_every_multipole -->
**Table 5.** Limber at every multipole for one observable, against the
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

Run the commands of the shared test units README of Cosmolike Core,
section "Running the Limber check", with `COCOA_PROJECT=lsst_y1`.

### The non-Limber to Limber transition <a name="nonlimber_projection"></a><a name="nonlimber_tolerance"></a>

The settings scan chooses `lmax_nonlimber` and the early-exit
tolerances `nonlimber_tolerance_gg` (clustering) and
`nonlimber_tolerance_gs` (galaxy–galaxy lensing) for MCMC and for
postprocessing. It scores each combination against the reference
$`\ell_{\max,\rm NL}=800`$ with both early exits off, and compares
$`\ell_{\max,\rm NL}=600`$ with the reference to check convergence. The
joint refinement attributes the error of the MCMC setting to
`lmax_nonlimber` and to the integration level. The shared test units
README of Cosmolike Core, section "The non-Limber to Limber
transition", explains both criteria and both checks.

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

The settings scan walks its candidates in the fixed order of the shared
section and selects with its rule; the post setting must pass at the
held points as well as at the broad points.

<!-- results: nonlimber_settings_scan -->
**Table 6.** The settings scan of `lmax_nonlimber` and the early exits.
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

**How to read Table 6.** The MCMC row must stay below 0.2 at every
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
**Table 7.** The joint refinement. Each row compares a setting with the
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
**Table 8.** The most sensitive of the boundary points: Δχ² of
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

**How to read Tables 7 and 8.** The first row of Table 7 is the whole
error of the MCMC setting. The cap-only row and the two level-only rows
split it: the larger of them names the control that carries the error.
A change of the integration level changes every block of the data
vector, cosmic shear included, so the level-only rows also contain the
cosmic-shear part of the native integration error (Table 2). Table 8
shows, at the boundary point most sensitive to `lmax_nonlimber`, the MCMC
$`\ell_{\max,\rm NL}`$ with its early exits against every higher $`\ell_{\max,\rm NL}`$,
all at the MCMC level. The record does not score the post setting.

### Low-rank clustering <a name="nonlimber_lowrank"></a>

FKEM projects only the linear part of the galaxy power spectrum
exactly. The low-rank engine factorizes the full spectrum of each lens
bin with a truncated singular-value decomposition (SVD) and projects
every term exactly. The two engines therefore differ in the nonlinear
part and in the terms of a second-order bias $`b_2`$, which FKEM
computes only in Limber. The shared test units README of Cosmolike
Core, section "Low-rank clustering", explains both engines.

#### At the fiducial <a name="nonlimber_lowrank_fiducial"></a>

The test computes the 3×2pt NLA fiducial with FKEM and with rank-5 SVD,
both at $`\ell_{\max,\rm NL}=225`$. The distance between the two
engines must stay below 0.2, and it must agree within 10% with the
value stored for this project.

#### The quadratic-bias study <a name="nonlimber_bias_study"></a>

The study frees $`b_2`$ independently in the five lens bins, with
$`-3<b_2<3`$, and keeps the linear-bias priors and amplitude cuts. At
integration level 0, it compares FKEM with SVD ranks 5 (the rank of the
likelihood yamls) and 16 (the largest they accept). All three use
$`\ell_{\max,\rm NL}=250`$ with both early exits off. The MCMC
`lmax_nonlimber` is 225; Table 9 adds the reference values.

##### Cosmologies and nuisance parameters <a name="nonlimber_points"></a>

The study has its own broad and focused points in all sampled ΛCDM
cosmology and nuisance parameters, the second-order biases $`b_2`$
included (Figure 4). Its focused points come from its own Fisher
matrix, around a fiducial $`b_2`$ that follows from the linear bias of
each bin through the fit of the shared section; the derivatives use
CosmoLike's `accuracyboost: 2` and `integration_accuracy: 4`.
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

The study is repeated at $`\ell_{\max,\rm NL}=225`$,
$`\ell_{\max,\rm NL}=600`$ and $`\ell_{\max,\rm NL}=800`$. The latter
two values come from the stability check and the reference of the
settings scan (the section
[The non-Limber to Limber transition](#nonlimber_projection)). The
study passes when $`\Delta\chi^2<0.2`$ at every focused point; the broad
points are reported.

<!-- results: bias_engines -->
**Table 9.** The engines at each $`\ell_{\max,\rm NL}`$ value, at the focused and broad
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

Both non-Limber engines integrate over comoving distance on a grid that
ends at a maximum redshift, `nonlimber_zmax`. The project sets
$`z_{\rm max} = 4.5`$; the library default, restored by a reset of the
native state, is 4.0. The endpoint test checks that the endpoint
behaves as a setting of its own; it does not measure how accurate
$`z_{\rm max} = 4.5`$ is (the shared test units README of Cosmolike
Core, section "The radial endpoint"). Its sequence tests run FKEM and
rank-5 SVD with NLA and with TATT, with `nonlimber_lowrank_lmax` and
`lmax_nonlimber` both at 200.

**Table 10.** The checks of the endpoint test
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

The key `nonlimber_accuracyboost` sets the density of the non-Limber
radial grid. The scan scores boosts 1, 2 and 4 against the reference,
boost 8, at the N-random-models points (the section
[The non-Limber to Limber transition](#nonlimber_tolerance_points)),
with the 3×2pt NLA example; boost 16 checks that the reference has
converged. The shared test units README of Cosmolike Core, section
"Radial grid density", explains the grid and the scan.

<!-- results: radial_grid_density -->
**Table 11.** Largest Δχ² against boost 8 for each `nonlimber_accuracyboost`,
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

**How to read Table 11.** The MCMC setting is the smallest boost that
stays below 0.2 at every focused point. The post setting is the
smallest that also stays below 0.2 at every broad and held point; the
records name both and Table 3 lists them. The boost-16 row gives the
distance of the finer reference from boost 8, which must stay far below
0.2 for the reference to count as converged.

### Running the non-Limber checks <a name="nonlimber_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the non-Limber checks", with `COCOA_PROJECT=lsst_y1`.
They run the fiducial projection checks, the engine switch, the
endpoint check, the quadratic-bias study (Figures 4 and 5), the radial
grid density scan (Table 11) and the transition checks (Tables 6 to 8).

## Grid checks in ΛCDM <a name="grid_checks"></a>

CosmoLike fills several lookup tables before it integrates along the
line of sight, and the global `accuracyboost` refines all of them at
once. The grid checks refine one table at a time: if each table passes
on its own, the MCMC and postprocessing settings can keep
`accuracyboost` at its MCMC value. Each check changes one key, which
multiplies the number of intervals of one grid (Table 12). The checks
use the likelihoods, points and selection rule of the native
integration check, with every other setting at its MCMC value. The
shared test units README of Cosmolike Core, section "Grid checks",
describes each grid.

**Table 12.** The grid keys. Candidates are listed in the order the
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
`chains/accuracy_grid_scan/<effect>_<probe>_<bank>.txt`;
the committed records are
`figures/accuracy_grid_<effect>_<probe>_<bank>.txt`.

### Redshift nodes of P(k, z) <a name="grid_pk_z"></a>

The key `pk_z_refinement` multiplies the number of redshift intervals
of the matter-power tables that CosmoLike interpolates.

<!-- results: pk_z_nodes -->
**Table 13.** Redshift nodes of P(k, z): the selected settings and their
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

The key `pk_k_refinement` multiplies the number of wavenumber
intervals of the same tables.

<!-- results: pk_k_nodes -->
**Table 14.** Wavenumber nodes of P(k, z): the selected settings and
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

The key `lensing_efficiency_refinement` multiplies the number of
intervals of the scale-factor grid of the source-bin lensing
efficiencies. The same grid also sets the scale-factor tables of the
halo model, which lsst_y1 does not use.

<!-- results: lensing_efficiency -->
**Table 15.** Scale-factor grid of the lensing efficiencies: the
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

Only the TATT likelihoods read the FAST-PT tables, so the check runs on
them, with the pairs (`fastpt_refinement`, `internal_accuracyboost`) of
Table 12. A null check confirms that the NLA likelihood of each probe
gives the same data vector, bit for bit, at the first candidate and at
the reference; the record of each run states the result.

<!-- results: fastpt_grids -->
**Table 16.** FAST-PT grids: the selected settings and their largest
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

Run the commands of the shared test units README of Cosmolike Core,
section "Running the grid checks", with `COCOA_PROJECT=lsst_y1`. Its
last step draws Figure 6.

## Limited N-random-models check in ΛCDM <a name="nmodels_check"></a>

The checks before this one each change one family of settings. This
check raises several numerical settings simultaneously, including the
global `accuracyboost`, and compares the MCMC settings with that
reference (Table 17) at several points. Its MCMC and postprocessing
settings inherit the selections of the narrower checks. The Cosmolike
Core README and the shared test units README of Cosmolike Core, both in
the section "The N-random-models check", explain the check.

The check is limited in two ways:

- the test runs only on 3×2pt with NLA;
- the test's reference keeps the non-Limber keys at their MCMC values,
  but its global `accuracyboost` of 3 still tightens the non-Limber
  calculation: it divides both early-exit tolerances by 5 and makes the
  non-Limber radial grid four times denser. The section
  [The non-Limber checks in ΛCDM](#nonlimber_checks) studies the
  non-Limber settings one at a time.

**The settings it tests.** Table 17 lists the raised settings of the
reference; they change simultaneously.

<a name="accuracy_raised_settings"></a>

<!-- results: nmodels_settings -->
**Table 17.** The settings of the check: the MCMC values of the baseline
copies, the reference, and the finer reference, which raises only the
integration multipliers to show that the reference has converged. In
parentheses, the value the code uses after the global `accuracyboost`.
The bold rows name the check that selects each group of keys. The
Cosmolike Core README, section "Accuracy checks", explains each setting.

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

The native integration check already chose the post integration
setting. This search finds which of the other CosmoLike and CAMB
settings must also be raised for postprocessing, and at what cost, at
one point: the broad point with the largest MCMC distance in the
N-random-models record. It starts from the MCMC settings with the post
integration setting of the native integration check (the gray band of
Figure 2, read from its
[selection record](figures/native_integration_selection.txt)) and
raises each other setting to its value in Table 17, one at a time
(`accuracyboost` also at 1.5 and 2), then all together. The shared test
units README of Cosmolike Core, section "The N-random-models check",
explains the search and its timings.

<!-- results: cost_search -->
**Table 18.** The configurations of the search and their Δχ² against
the two references of the search: the reference of Table 17 with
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

**How to read Table 18.** The rows give the post integration setting
alone, each other setting raised alone on top of it, and all of them
raised together. A row with $`\Delta\chi^2 < 0.2`$ removes the error at
this point, and its full-time column gives the price. The two time
columns are percentages of different reference times, so they cannot
be subtracted from each other.

### Running the N-random-models check <a name="nmodels_running"></a>

Before changing a setting of this check or regenerating its
references, read the appendix section
[FAQ: Where does the N-random-models check read its settings?](#nmodels_settings).
Run the commands of the shared test units README of Cosmolike Core,
section "Running the N-random-models check", with
`COCOA_PROJECT=lsst_y1`. They draw Figure 8 into the folder of
`COCOA_ACCURACY_NMODELS_FIGURES` and run the postprocessing search
(Table 18). The steps below redraw Figure 8 from its saved
measurements.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. The redraw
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

**Step :two:**: Create the output folder.

```bash
mkdir -p projects/lsst_y1/chains/plot_nmodels
```

**Step :three:**: Redraw Figure 8 without running CAMB or CosmoLike.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py \
  --plot-nmodels example2 \
  --output projects/lsst_y1/chains/plot_nmodels/accuracy_nmodels75_example2.png
```

It reads the [75 scores](figures/accuracy_nmodels75_example2_seed137.txt),
the two point tables, the fiducial and the ΛCDM contours.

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

The shared test units README of Cosmolike Core, section "The w0waCDM
checks", explains the method of both checks.

## Native integration accuracy in w0waCDM <a name="cosmolike_postprocessing"></a>

The native integration check in w0waCDM repeats the check of the
section [Native integration accuracy in ΛCDM](#native_integration_accuracy)
with $`w_0`$ and $`w_a`$ free, for cosmic shear and 3×2pt with NLA, at
the broad w0wa points. The focused points already pass at the MCMC
settings (Table 21), so only the broad tail needs a post setting. The
scan also raises the other CosmoLike settings: `accuracyboost`,
`internal_accuracyboost`, `lmax` and, for 3×2pt, `lmax_nonlimber`,
while CAMB keeps the MCMC settings of the w0wa example.

The last two rows of Table 19 give the settings of the reference and
of the finer reference. The finer-reference row gives the distance
between the two references, which must stay far below
$`\Delta\chi^2 = 0.2`$ for the reference to count as converged.

<!-- results: native_w0wa -->
**Table 19.** The largest Δχ² at the broad w0wa points, with the number
of points at or above 0.2 in parentheses; in the finer-reference row,
the distance of the reference from the finer reference. An empty cell:
the row is the reference, so the distance is not defined. An integration
setting is written as the four values (`integration_accuracy`,
`integration_accuracy_ss`, `integration_accuracy_gs`,
`integration_accuracy_gg`). Settings a row does not name
stay at their MCMC values, with two exceptions: a row raising
`lmax_nonlimber` turns both early exits off, and a row raising
`accuracyboost` lowers `kmax_boltzmann` so that `accuracyboost` ×
`kmax_boltzmann`, the k range asked of CAMB, keeps its MCMC value.
[Shear record](w0wa_accuracy/shear/cosmolike_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)

| Settings (CAMB at the MCMC settings) | Cosmic shear, NLA | 3×2pt, NLA |
| --- | ---: | ---: |
| MCMC settings, integration (0, 1, 1, 1) | 0.84 (3) | 5.66 (11) |
| Integration only, the grid row with the smallest largest Δχ² (shear (7, 1, 1, 1); 3×2pt (6, 1, 1, 1)) | 0.24 (1) | 0.47 (3) |
| `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000, at integration (0, 1, 1, 1) | 0.71 (2) | 5.30 (9) |
| Selected: `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and integration (0, 4, 1, 1); for 3×2pt also `lmax_nonlimber` at 400 with both early exits off | 4.5×10⁻³ (0) | 8.9×10⁻³ (0) |
| Reference: integration (7, 2, 2, 2), `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000; for 3×2pt also `lmax_nonlimber` 800 with both early exits off |  |  |
| Finer reference: integration (7, 4, 4, 4), the other settings of the reference | 9.4×10⁻⁸ (0) | 1.3×10⁻⁷ (0) |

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

The scan walks the candidates of the shared section in its fixed order.
A candidate is eligible only when it is at least as strict, key by key,
as both the MCMC setting and the ΛCDM postprocessing setting of
Table 1.

**How to read Table 19.** Each row raises one family of settings, or
several together, and gives the largest broad-point Δχ² with the
number of points at or above 0.2. The selected row is the first
candidate of the scan order that is eligible and stays below
$`\Delta\chi^2 = 0.2`$ at every broad point. Eligible means at least as
strict, key by key, as both the MCMC setting and the ΛCDM
postprocessing setting of Table 1.

The integration-only row and the row that raises `accuracyboost`,
`internal_accuracyboost` and `lmax` alone show which settings carry the
broad tail; the records of Table 19 hold every candidate. The selected
row gives the CosmoLike post settings of Table 1. Table 1 takes its
CAMB settings from the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy).

### Running the native integration check in w0waCDM <a name="cosmolike_postprocessing_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the w0waCDM checks", part "Run the native integration
check in w0waCDM", with `COCOA_PROJECT=lsst_y1`. They write the records
of Table 19.

## Limited N-random-models check in w0waCDM <a name="lcdm_w0wa_accuracy"></a>

This check compares the MCMC prediction in w0waCDM with a reference
that raises several numerical settings simultaneously (Table 20),
`lmax_nonlimber` and the early exits included. Its ladder starts from
the ΛCDM numerical setting, the settings of the baseline copy of the
ΛCDM example with $`w_0`$ and $`w_a`$ free, and adds one family of
settings per candidate: non-Limber early exits off, a higher
`lmax_nonlimber`, the CAMB accuracy, and all settings raised. The
shared test units README of Cosmolike Core, section "The limited
N-random-models check in w0waCDM", explains the ladder. The check is
limited in two ways:

- it runs only on cosmic shear and 3×2pt with NLA;
- `nonlimber_accuracyboost` stays at its MCMC value; the section
  [Radial grid density](#nonlimber_density) tests that grid alone in
  ΛCDM.

<!-- results: w0wa_scan_settings -->
**Table 20.** Settings of the w0wa scan: the ΛCDM numerical setting,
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

Table 21 names the selected MCMC setting of each probe: the ΛCDM
numerical setting, or a stricter candidate that qualifies as an
affordable upgrade under the rule of the shared section. The records
give the cost and median of every candidate; the timings cover
CosmoLike and CAMB, not the whole Cobaya step.

<!-- results: w0wa_selected -->
**Table 21.** The selected w0wa MCMC settings at the focused and broad
points; in parentheses, the number of broad points at or above 0.2.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 9.1×10⁻³ | 0.85 (3) |
| 3×2pt | the ΛCDM numerical setting | 0.016 | 5.09 (11) |

The last candidate of Table 20 (all raised) is the source of the CAMB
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
reference of Table 20 at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the last candidate of Table 20 (all raised).

### Running the limited N-random-models check in w0waCDM <a name="lcdm_w0wa_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the w0waCDM checks", part "Run the limited
N-random-models check in w0waCDM", with `COCOA_PROJECT=lsst_y1`. They
draw Figures 10 and 11.

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions (Table 23). The test requires every
[focused point](#the_tests) to keep that distance below 0.2 for both
probes; the broad points are reported with their distances.

The driver, [compare_emulator_camb.py](../compare_emulator_camb.py),
compares a pure EMUL2 prediction with a CAMB prediction at the broad
and focused points of each probe, with the same $`H_0`$, HMCode2020
prescription, mask and survey precision. The shared test units README
of Cosmolike Core, section "Testing a hybrid emulator", explains the
comparison.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis box of the shared section and the emulator support cuts (the
parameter range in which the emulators were trained). Saved points and
plots keep the ranges recorded when they were made. The two saved
benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), also
include the EMUL2 support priors of Table 22, so the Fisher matrix, its
bounded samples, the contours and the focused points stay inside the
emulator range.

<!-- results: emul2_caps -->
**Table 22.** The EMUL2 support priors that the hybrid-emulator test
accepts in the `prior` block of a benchmark, and the bound each sets:
the joint baryon-density cap ($`h = H_0/100`$), then the one-parameter
caps, whose bounds the test adds to its box of allowed values. The test
refuses a prior of the same name with another expression.

| Prior | Bound |
| --- | --- |
| `emulator_omegabh2_cap` | $`\Omega_b h^2 < 0.035`$ |
| `emulator_ns_cap` | $`n_s \le 1.0625`$ |
| `emulator_w_cap` | $`w_0 \ge -1.35`$ |
| `emulator_w0pwa_cap` | $`w_0 + w_a \le -0.7`$ |

The other sampled parameters
keep the project priors. The test refuses a supplied point table with a
row outside the box, bounds included.

## Saved comparison figures <a name="emulator_figures"></a>

Both benchmarks use the MCMC settings of the examples (the section
[Summary of recommended settings](#recommended_settings)), with the
early-exit tolerances of each example. Every pair of predictions was
finite and inside the support cuts.

<!-- results: emul2_distances -->
**Table 23.** Distance between the EMUL2 and CAMB predictions at the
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

The pytest version of the comparison lives in `test_emul2.py`; its file
and folder names and the `--kind e5` option call this test `e5`. It
reads the saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings, and contains the CAMB block of its
example, which the physics guard of the shared section checks.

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
each point came from.

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Running the hybrid-emulator comparison", with
`COCOA_PROJECT=lsst_y1`. The same section redraws a saved comparison
(Figures 12 and 13).

### Regenerating the saved Fisher calibration <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark: the point tables `prior_25_joint.txt` and
`focused_25_joint.txt` and the record `reference.json`, in a folder
below `chains/`. It leaves `tests/fisher_reference/` unchanged, and the
end-to-end run does not run it. The shared test units README of
Cosmolike Core, section "Running the hybrid-emulator comparison", part
"Regenerate a saved Fisher calibration", gives the commands, with
`COCOA_PROJECT=lsst_y1`.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number. A derivative
subtracts nearby predictions, so it amplifies their numerical noise:
numerical steps that the likelihood tolerates can still bias a
derivative. The MCMC settings are therefore never used for derivatives,
and the Fisher settings are selected separately. The Fisher setting is
the first setting of the ladder above the MCMC settings for which every
more accurate setting changes every estimated FoM by less than 1%. The
shared test units README of Cosmolike Core, section "Checking a Fisher
figure of merit", explains the FoM targets, the noise model and this
rule.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 25. The ladder of Table 25
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 24 compares the bold row
with the examples.

<!-- results: fisher_controls -->
**Table 24.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts. The rows after the early-exit row list the settings that
every row of the FoM ladder (Table 25) keeps at the MCMC value. Mpc⁻¹:
the unit of a wavenumber.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0.0001, 0.0001 | off (0, 0) |
| CosmoLike `lmax_nonlimber` | 225 | 225 |
| CosmoLike `integration_accuracy_ss` | 1 | 1 |
| CosmoLike `integration_accuracy_gs` | 1 | 1 |
| CosmoLike `integration_accuracy_gg` | 1 | 1 |
| CosmoLike `lmax` | 3×2pt 65000; shear 50000 | 3×2pt 65000; shear 50000 |
| CosmoLike `kmax_boltzmann` (Mpc⁻¹) | 5 | 5 |
| CAMB `kmax` (Mpc⁻¹) | 10 | 10 |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together (Table 24). It
also turns the non-Limber early exit off for every derivative: a switch
multipole that moves with the parameters puts steps into the
finite-difference derivatives
(the section
[The non-Limber to Limber transition](#nonlimber_projection)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every row of the ladder keeps the
settings that Table 24 lists after the early-exit row.

The likelihood requests the matter power up to `accuracyboost` ×
`kmax_boltzmann`, and the larger of this request and the CAMB `kmax`,
the maximum transfer wavenumber, wins. Table 25 gives the resulting
limit of each row.
[FoM driver](../check_fom_convergence.py) · the section
[The non-Limber to Limber transition](#nonlimber_projection)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks the three FoM targets of the shared section
separately.

<!-- results: fom_ladder -->
**Table 25.** The FoM ladder. The bold row is the Fisher setting, the
`# selected Fisher setting` line of each probe's record. The
CAMB column gives `AccuracyBoost` / `k_per_logint`. The matter-power
column gives the largest wavenumber of the matter power: the larger of
`accuracyboost` × `kmax_boltzmann` and the CAMB `kmax`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three targets.
[Cosmic shear record](../fisher_reference/forecast_shear/fisher/fom_accuracy.tsv) ·
[3×2pt record](../fisher_reference/forecast_3x2pt/fisher/fom_accuracy.tsv)

| CosmoLike `accuracyboost` | Integration level | CAMB | Matter power up to (Mpc⁻¹) | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | 10 | — | — |
| **2** | **4** | **2/50** | **10** | **8.8×10⁻³%** | **0.045%** |
| 3 | 5 | 3/75 | 15 | 3.2×10⁻³% | 3.6×10⁻³% |
| 4 | 6 | 4/100 | 20 | 4.6×10⁻⁴% | 2.1×10⁻⁴% |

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

The derivative steps follow the default of the shared section. Both
benchmarks use an absolute step of $`2\times10^{-4}`$ for the photo-z
shift of source bin 5, `LSST_DZ_S5`.

## Non-Limber early exits inside a derivative stencil <a name="fom_stencil"></a>

The non-Limber early exit (the section
[The non-Limber to Limber transition](#nonlimber_projection)) can move
by one block of multipoles between two nearby parameter values, and a
Fisher derivative then picks up a step that is not physics. The test
uses the [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml),
around $`w_0=-0.9`$, $`w_a=0`$, and evaluates a five-point stencil in
$`w_0`$, $`w_a`$ and the linear bias $`b_1^{(5)}`$ of the highest lens
bin (the shared section, "The stencil check"). The test passes when:

- the noise estimate, the covariance-weighted norm of the fourth
  difference divided by $`\sqrt{70}`$, stays below 0.002;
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

Run the commands of the shared test units README of Cosmolike Core,
section "Running the FoM checks", with `COCOA_PROJECT=lsst_y1`. They
reproduce the records of Table 25 and run the stencil check of
Table 26.

# Frozen regression and likelihood checks <a name="frozen_regression"></a>

These checks catch unintended changes to the predictions. The frozen
regression tests evaluate the cosmic-shear, 2×2pt and 3×2pt
configurations at fixed parameters and compare each χ² with the value
stored in `tests/frozen/` (the section
[Regression against a frozen snapshot](#test_snapshots)). The
likelihood check computes the 3×2pt χ² again with NumPy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

## Running the frozen regression and likelihood checks <a name="frozen_regression_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen regression and likelihood checks", with
`COCOA_PROJECT=lsst_y1`.

# The sector-ladder cache check <a name="cache_ladder"></a>

Between evaluations, CosmoLike reuses the internal tables whose input
parameters did not change, and a reuse bug returns a prediction that
belongs to an earlier parameter point. This check walks a ladder of
parameter changes, sector by sector, and requires every step to change
the prediction and the reversed ladder to reach the same final vector
bit for bit. The Cosmolike Core README explains the check in its
section "The sector-ladder cache check".

**Table 27.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | the frozen 3×2pt configuration (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | the frozen 3×2pt configuration with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

## Running the sector-ladder cache check <a name="cache_ladder_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The sector-ladder cache check", with `COCOA_PROJECT=lsst_y1`.

# The per-observable multiplier check <a name="native_multiplier_test"></a>

Each observable has its own multiplier, `integration_accuracy_ss`,
`integration_accuracy_gs` or `integration_accuracy_gg`, which scales
its number of integration nodes on top of the global level. This test
checks that each key reaches the integral of its own observable and no
other, at the frozen 3×2pt point, and that the code notices a change.
In LSST Y1, galaxy–galaxy lensing and galaxy clustering use the
non-Limber FKEM method, so the test also checks that their multipliers
reach the Limber integrals FKEM uses as inputs. The shared test units
README of Cosmolike Core, section "The per-observable multiplier
check", lists every assertion.

## Running the per-observable multiplier check <a name="native_multiplier_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The per-observable multiplier check", with
`COCOA_PROJECT=lsst_y1`.

# Setting sequences <a name="setting_sequences"></a>

Interactive work, a notebook for example, changes settings on an
already initialized likelihood instead of restarting Python, and a
missed internal reset would then leave part of the prediction at the
old setting. This check requires bit-for-bit agreement with a clean
start for every supported change, and a clear refusal for every change
the loaded data layout cannot survive. The Cosmolike Core README
explains the shared mechanism in its section "Setting sequences".

The sequences start from the cosmic-shear example (five source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

## Running the setting sequences <a name="setting_sequences_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Setting sequences", with `COCOA_PROJECT=lsst_y1`. For example,
the source-bin sequence reports:

```text
step 2: 1872 entries, in-process == fresh
PASS step 2: exact equality, no numerical tolerance
step 3: 1300 entries, in-process == fresh
PASS step 3: exact equality, no numerical tolerance
```

Here the number of source bins goes back from six to five.

# The photo-z convention checks <a name="photoz_conventions"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors. The analysis reads the source and lens redshift
distributions $`n(z)`$ from tabulated files, which do not state where
each tabulated value sits inside its bin or how to interpolate between
rows. This check changes one convention at a time at the frozen
cosmic-shear fiducial and measures how much each alternative moves the
prediction; Table 28 lists the conventions. The Cosmolike Core README
explains the shared mechanism in its section "Photo-z convention
checks".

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
CAMB: changing one reading convention, reconstruction or interpolation
choice must update the sampled curves and their bin means, and
restoring it must recover the original values bit for bit.

## Running the photo-z convention checks <a name="photoz_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "The photo-z convention checks", with `COCOA_PROJECT=lsst_y1`.
Its Step :three: draws Figures 14 and 15. LSST Y1 adds one check of the
histogram-plus-Akima reconstruction (Akima: a local cubic interpolation
that limits overshoot), on uniform and irregular redshift bins.

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`).

**Step :one:**: Set four OpenMP threads and one BLAS thread. This check
measures no times; the step compares one thread with this count.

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

**Step :two:**: Run the histogram-plus-Akima reconstruction checks.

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

Baryonic feedback is the change of the small-scale matter power by gas
processes in halos, which the likelihood represents with optional
feedback models. These checks measure the numerical error of the MCMC
settings with each feedback model turned on, and they confirm that each
feedback prediction still equals its frozen value. The Cosmolike Core
README explains the shared mechanism in its section "Baryonic feedback:
accuracy and drift".

## Running the baryonic feedback checks <a name="baryon_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Baryonic feedback checks", with `COCOA_PROJECT=lsst_y1`.

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value
in the [reference scores](../frozen/reference_chi2.json). The
repeatability checks evaluate the same point on its own and again after
nine other evaluations, and compare the two scores. The distance
between the EMUL2 and CAMB predictions belongs to the section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

## Running the frozen emulator checks <a name="advisory_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "Frozen emulator checks", with `COCOA_PROJECT=lsst_y1`. The
same section says how to read a frozen-score result and a
repeatability result.

# Scale-cut diagnostics <a name="scale_cut_diagnostics"></a>

A scale cut removes the data points that depend on wavenumbers outside
the trusted range of the matter-power model, and choosing one requires
knowing which wavenumbers each observable responds to. These
diagnostics compute that response; they describe the sensitivity of the
measurement and remove no survey bins. The shared test units README of
Cosmolike Core, section "Scale-cut diagnostics", defines the responses
and the clustering cut.

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, the check computes the response of the shear
spectra $`C_\ell`$ and correlation functions $`\xi_\pm(\theta)`$ to
the matter power at each wavenumber.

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
$`k_{\rm max}/D(z)`$, with $`k_{\rm max}`$ the cut at $`z = 0`$, into
a low-wavenumber (IR) and a high-wavenumber (UV) part, and keeps
angular bins, from large angles down, until the UV fraction reaches 5%.
The test runs the cut with Limber, FKEM and low-rank SVD (the section
[The non-Limber checks in ΛCDM](#nonlimber_checks) defines them).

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

Run the commands of the shared test units README of Cosmolike Core,
section "Scale-cut diagnostics", with `COCOA_PROJECT=lsst_y1`. Its
Steps :three: and :four: draw Figure 16. The steps below recompute
Figure 17.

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

**Step :two:**: Recompute the window curves and Figure 17 in a fresh
directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output projects/lsst_y1/chains/nonlimber_bias_study
```

**Step :three:**: Redraw from the saved arrays without evaluating a
model.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output projects/lsst_y1/chains/nonlimber_bias_study
```

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. Test NL1 predicts
cosmic shear and test NL2 the full 3×2pt data vector at the same
cosmologies, with gravity-only HMCode2020, with HMCode2020 and feedback
at $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$, and with EE2, and scores each
HMCode prediction against the EE2 prediction on the selected mask. The
Cosmolike Core README, section "Nonlinear matter power from HMCode2020
and EuclidEmulator2", lists the three prescriptions. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

<!-- results: hmcode2020_vs_ee2 -->
**Table 30.** Distance of each HMCode2020 prediction from EE2: median
and range over the cosmologies, with the frozen survey mask.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 43.83 (1.04–76.07) | 161 (27.98–229) |
| 3×2pt | 46.45 (1.50–83.12) | 167 (29.03–241) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

**Figure 18.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at the cosmologies of Table 30.
[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

## Running the HMCode2020 and EuclidEmulator2 comparison <a name="halofit_ee2_running"></a>

Run the commands of the shared test units README of Cosmolike Core,
section "HMCode2020 and EuclidEmulator2", with `COCOA_PROJECT=lsst_y1`.
Its Step :three: redraws Figure 18.

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
The shared checks (the Cosmolike Core README, section "The CFASTPT vs FAST-PT sweep")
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
entry of Table 31 is the largest prediction distance from CFASTPT over
those points, with the frozen mask. The refined calculation doubles
the two grid boosts of the Python FAST-PT block from 1 to 2:
`accuracyboost`, the density of its output table, and
`internal_accuracyboost`, the density of its convolution grid.

<!-- results: fastpt_grid_accuracy -->
**Table 31.** Largest distance from CFASTPT over the TATT points, at the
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

Table 31 lists the largest distance at the MCMC settings, with the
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

**Step :four:**: Redraw the committed comparison into
`chains/plot_fastpt_sweep/`.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/lsst_y1/chains/plot_fastpt_sweep/fastpt_grid_comparison.png
```

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build, which constructs the
emulator once, caches its data, evaluates in parallel and interpolates
bilinearly instead of bicubically. The change of interpolation is why
these tests compare the final shear prediction of that build with the
unmodified EE2 code. The README of the modified build,
`external_modules/code/euclidemu2/README.md`, section "Cocoa
modifications to EuclidEmulator2", has the details, and the Cosmolike
Core README, section "The EE2 modification tests", explains the tests.
They pass when:

- the shear prediction distance stays below $`\Delta\chi^2 = 0.2`$ at
  every cosmology (Figure 20);
- the repeated-evaluation check gives the same result after nine other
  cosmologies.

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

Run the commands of the shared test units README of Cosmolike Core,
section "The EE2 modification tests", with `COCOA_PROJECT=lsst_y1`.
Its Step :four: redraws Figure 20.
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendices about the terms and the run <a name="appendix_run"></a><a name="appendix"></a>

## :interrobang: FAQ: What do the survey terms mean? <a name="terms"></a>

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

The shared test units README of Cosmolike Core, FAQ "What do the terms
of the data-vector guides mean?", defines the other terms of this
guide: IA, NLA and TATT; Limber, non-Limber and FKEM; `lmax_nonlimber`
and the early exits; EE2 and EMUL2; $`\Delta\chi^2`$; the MCMC and
postprocessing settings; the fiducial, focused, broad and held points;
w0waCDM and CPL; and the FoM.

## :interrobang: FAQ: What does each file do? <a name="test_files"></a>

**Table 32.** What each file of `tests/data_vector/` does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race-condition check). |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| [plot_test_points.py](plot_test_points.py) | Draw Figures 1 and 9 from the saved point tables. |
| [plot_nmodels_points.py](plot_nmodels_points.py) | Draw Figure 7 from the saved N-random-models point tables. |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with the reference at focused and broad points; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| [generate_native_integration_figure.py](generate_native_integration_figure.py) | Redraw Figure 2 from the saved native-integration selection table. |
| [cost_diagnostic_table.py](cost_diagnostic_table.py) | Print Table 18 from the saved cost-diagnostic record. |
| [test_w0wa_accuracy.py](test_w0wa_accuracy.py) | Score the full MCMC settings against the reference at 25 focused and 25 broad w0wa points for shear and 3×2pt. |
| [score_w0wa_broad_baseline.py](score_w0wa_broad_baseline.py) | Score the ΛCDM MCMC settings on the same 25 broad w0wa points and compare them with the selected w0wa settings. |
| [score_w0wa_table1_post.py](score_w0wa_table1_post.py) | Score the Table 1 postprocessing setting as one setting at the w0wa points, against the stored finer reference. |
| [plot_lcdm_w0wa_space.py](plot_lcdm_w0wa_space.py) | Draw Figure 10 from the saved points and contours. |
| [plot_lcdm_w0wa_accuracy.py](plot_lcdm_w0wa_accuracy.py) | Draw Figure 11 from the saved records. |
| [plot_cosmolike_postprocessing.py](plot_cosmolike_postprocessing.py) | Draw the w0wa postprocessing scan of each probe from its saved record. |
| [accuracy_grid_scan.py](accuracy_grid_scan.py) | Refine one lookup-table grid at a time and select its MCMC and postprocessing settings (Tables 12 to 16). |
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
| [nonlimber_settings_scan.py](nonlimber_settings_scan.py) | Scan `lmax_nonlimber` and the early exits and select the MCMC and postprocessing non-Limber settings (Table 6). |
| [nonlimber_boost_scan.py](nonlimber_boost_scan.py) | Scan `nonlimber_accuracyboost` on the N-random-models points (Table 11). |
| [nonlimber_limber_scan.py](nonlimber_limber_scan.py) | Score Limber at every multipole for one observable at a time on the N-random-models points (Table 5). |
| [nonlimber_joint_refinement.py](nonlimber_joint_refinement.py) | Separate the cap and integration-level errors of the MCMC non-Limber setting (Tables 7 and 8). |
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

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a><a name="memory_estimate"></a>

[run_uofa.sbatch](run_uofa.sbatch) is this project's SLURM example for
the University of Arizona (UofA) cluster: one node, 18 MPI ranks × 5
OpenMP threads, nine ranks per socket. It requests the `high_priority`
partition, `user_qos_timeifler` QoS and `timeifler` account; `sbatch`
options override them. Follow the shared test units README of
Cosmolike Core, FAQ "How do I run the data-vector tests on a cluster?",
with `COCOA_PROJECT=lsst_y1`, and check the memory with its estimate
step first. On a laptop, even one rank may not fit the finest settings
of the tests: run those steps on a cluster.

The shared FAQs "How do I move a run to a laptop?" and "How do I resume
a run or repeat a step?" cover the rest of a cluster run. The run
changes no yaml: its `recommended_settings.tsv` lists the settings the
run selected, and users copy them into their own yamls.

# Appendices about the stored inputs <a name="appendix_inputs"></a>

The shared test units README of Cosmolike Core, FAQ "What are the
stored references and receipts?", explains the reference store
`tests/data_vector/references/`, when a stored reference is reused and
how to force a recompute.

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The shared checks (the Cosmolike Core README, section "Frozen references and the race check")
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a fully resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples. Table 33 lists the saved files.

**Table 33.** Saved files of the snapshot.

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
(the Cosmolike Core README section
"Frozen references and the race check"
explains why).

## :interrobang: FAQ: Where does the N-random-models check read its settings? <a name="nmodels_settings"></a>

The check compares two predictions at each of its points, and each
reads its settings from a different place.

- **The MCMC prediction** reads the baseline copy of the Evaluate YAML,
  [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml).
  In a run of `run_end_to_end.sh`, it reads the run's working copy
  instead.
- **The reference** uses the raised settings of Table 17. The
  CosmoLike values are set in
  [the project test settings](../cocoa_test_utils.py); the CAMB values
  by the shared high-accuracy CAMB settings. Keep both equal to Table 17,
  which quotes them.

Only a reviewed developer commit changes the baseline copy; the section
[Summary of recommended settings](#recommended_settings) lists its
settings.

What to check in the output:

- The run prints the settings each prediction resolved. The CAMB
  transfer limits are a quick check: the requested and effective
  limits are 10 and 10 Mpc⁻¹ at the MCMC settings, and the reference
  generator prints 50 and 120 Mpc⁻¹ at the reference settings.
- The test checks the resolved MCMC and reference configurations, the
  input coordinates, the recorded checksums of the saved files and the
  masked precision. If one of them does not match, the test stops:
  inspect the changed input.
