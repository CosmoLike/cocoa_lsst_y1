# Table of contents

1. [Overview](#overview)
2. [Building the covariance interface](#build)
3. [Running from the command line](#command_line)
4. [Running the covariance notebook](#running)
5. [Changing the covariance accuracy](#accuracy)
   1. [The three accuracy controls](#accuracy_controls)
6. [Reading the figures](#figures)
7. [Running the tests](#tests)
8. [Files](#files)
9. [Appendix](#appendix)
   1. [FAQ: Which accuracy settings are available?](#accuracy-settings)
   2. [FAQ: Which survey does the example use?](#survey)
   3. [FAQ: What does the calculation include?](#gaussian)
   4. [FAQ: How can users check convergence?](#convergence)
   5. [FAQ: How can users reuse the calculation?](#reuse)
   6. [Choosing the Gaussian spectra](#gaussian_spectra)

# Overview <a name="overview"></a>

> [!WARNING]
> **CLI for production; notebook wrappers for exploration.** Both routes
> share the same C kernels and survey inputs. Notebook array conversion and
> rearrangement add overhead; use the CLI for production and HPC runs.

[EXAMPLE_EVALUATE_COVARIANCE.ipynb](../EXAMPLE_EVALUATE_COVARIANCE.ipynb)
computes a real-space 3×2pt covariance with the layout of
[the supplied dataset](../data/lsst_y1_M1_GGL0.05.dataset). It keeps the
Gaussian (G), super-sample (SSC), connected non-Gaussian (cNG) and total
matrices separately. The example has 1,560 entries before cuts and 959 after
the dataset mask.

The shared reader applies the dataset mask to both axes of every component
and to the supplied total. The notebook plots their correlation matrices
together.

The five lens and five source redshift distributions and the 26 angular bins
match the LSST Y1 likelihood layout. The galaxy densities are forecast
choices written in the survey adapter
[`lsst_y1_covariance.py`](lsst_y1_covariance.py), guided by the LSST DESC
Science Requirements Document (SRD); the [survey FAQ](#survey) lists them.
The mask is M1 (`data/lsst_y1_M1_GGLOLAP0.05.mask`), the first of the six
scale-cut masks that `data/calculate_mask.py` writes.

By default the notebook computes the covariance in real space, the space
of the likelihood measurements, at `accuracy_boost: 1`. Users can add a
second boost for numerical comparisons and a Fourier-space companion. The
notebook reads the supplied matrix only for comparison and changes no
likelihood file.

The supplied covariance (`data/lsst_y1_cov`) was computed with the
Takahashi nonlinear power (CAMB Halofit `halofit_version: takahashi`).
The project's theory, in its data vectors and examples, uses
`halofit_version: mead2020`. The
[evaluate YAML](../EXAMPLE_EVALUATE_COVARIANCE.yaml) also sets
`mead2020`, so a covariance computed with the documented command uses
that model.

> [!NOTE]
> The galaxy/shear Gaussian calculation supports non-Limber clustering
> and galaxy–shear spectra, plus NLA or TATT intrinsic alignment.
> Shear–shear and higher-order TATT spectra remain Limber. SSC/cNG keep
> their zero-IA Limber model. The forecast uses massless neutrinos, linear
> galaxy bias, zero magnification/RSD and a spherical-cap footprint.
> These physical choices differ from the supplied likelihood matrices.
> Matching their measurement layout does not establish physical or numerical
> equivalence.

Matter-halo integrals run from **10⁻⁴⁰ to 10¹⁷ solar masses/h**, with the
shared `halo_mass_edges()` panels. I11, written $`I_1^1(k)`$, is the
halo-model mass integral of one halo profile weighted by the halo abundance
and the linear halo bias. Wynn's epsilon algorithm, which extrapolates a
sequence of partial sums, estimates the remaining low-mass tail of I11.

A residual completion keeps the unit response of I11 at zero wavenumber,
$`I_1^1(0)=1`$. Higher moments use their converged direct integrals. The
extended mass range keeps the fitted halo bias and multiplicity functions.
See the
[core halo-moment explanation](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/cosmolike/covariances/README.md#why-only-i11-uses-wynn-extrapolation).

# Building the covariance interface <a name="build"></a>

The default build omits covariance generation. The CLI, the notebook and the
covariance tests need the covariance build below. Likelihood evaluation with
a supplied covariance works in either build.

We assume Cocoa and the LSST Y1 project are installed, users have run
`conda activate cocoa`, the shell is Bash, and the current folder is
`cocoa/Cocoa`.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: enable the installed project.

    unset IGNORE_COSMOLIKE_LSST_Y1_CODE

**Step :three:**: enable covariance generation.

    unset IGNORE_COSMOLIKE_LSST_Y1_COVARIANCE

**Step :four:**: compile the project interface.

    source ./projects/lsst_y1/scripts/compile_lsst_y1.sh

> [!TIP]
> To keep the covariance build across sessions, comment out the matching
> export in
> [`set_installation_options.sh`](https://github.com/CosmoLike/cocoa/blob/main/Cocoa/set_installation_options.sh).
> Restart the Jupyter kernel after a rebuild.

# Running from the command line <a name="command_line"></a>

The Python runner computes the full galaxy–shear covariance in real space,
using the compiled production interface. It saves G, SSC, cNG and their
sum without plotting or opening a notebook. The runner and the notebook
share the numerical kernels and survey settings.

Construction timings and measurement conditions are maintained in
[Cocoa's main README](https://github.com/CosmoLike/cocoa#overview).
The timed construction includes first-use CosmoLike tables, spectra, halo
calculations, transforms and complete G + SSC + cNG matrix assembly.
It excludes the initial survey/CAMB setup, diagnostics and file writing.

We assume users have built the covariance interface in the current shell,
as in [Building the covariance interface](#build), so Cocoa is active and
the current folder is `cocoa/Cocoa`.

**Step :one:**: Select the number of OpenMP cores (below, we set it to 8).

  - Linux

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=close; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

  - macOS (arm)

        export OMP_NUM_THREADS=8; export OMP_PROC_BIND=disabled; \
        export OMP_PLACES=cores; export OMP_DYNAMIC=FALSE; \
        export OPENBLAS_NUM_THREADS=1; export MKL_NUM_THREADS=1

**Step :two:**: run the CLI.

    python ./projects/lsst_y1/covariance/compute_covariance.py \
        ./projects/lsst_y1/EXAMPLE_EVALUATE_COVARIANCE.yaml

The `.npz` archive contains the full matrix before likelihood scale cuts,
its components, measurement ordering, resolved settings and stage timings.
Existing output files require `--overwrite`; likelihood inputs are separate.

Set `covariance.space` to `real` or `fourier` to select the measurement.

The [evaluate YAML](../EXAMPLE_EVALUATE_COVARIANCE.yaml) uses Cobaya's YAML
reader, with the usual `theory`, `params`, `sampler: evaluate` and `output`
blocks. Fixed parameter values specify one cosmology; a parameter with a
prior must be supplied explicitly in `sampler.evaluate.override`. No MCMC or
random prior draw runs.

The evaluate YAML's `covariance` block sets `accuracy_boost: 1` and
`integration_accuracy: 0`, the baseline of the project's `default.yaml`.
Raising `accuracy_boost` (for example to 2) refines that baseline;
`integration_accuracy: 1` changes the quadrature level independently.

The other accuracy controls of Table 5 can also be set in the `covariance`
block. Use `space` for the measurement space. The OpenMP team comes only
from the environment variable `OMP_NUM_THREADS`; do not put a thread key in
the YAML.

`theory.camb.extra_args` supports `AccuracyBoost`, `kmax`, `k_per_logint`,
`lens_potential_accuracy` and `halofit_version`. CAMB's boost controls
CAMB; the covariance boost controls its own tables and cutoffs.

Paths in the YAML are relative to the working directory, `cocoa/Cocoa`.
`output` names the `.npz` archive. `--output` overrides its destination
for an HPC job; `--help` lists the command options.

# Running the covariance notebook <a name="running"></a>

We assume users have built the covariance interface in the current shell,
as in [Building the covariance interface](#build), so Cocoa is active and
the current folder is `cocoa/Cocoa`. The notebook uses the Python
environment activated by Cocoa.

**Step :one:**: start Jupyter.

    jupyter notebook --no-browser --port=8888

**Step :two:**: open the URL printed by Jupyter and select
`projects/lsst_y1/EXAMPLE_EVALUATE_COVARIANCE.ipynb`.

**Step :three:**: select **Kernel → Restart Kernel and Run All Cells**.

The notebook starts with `boosts = [1]` and `spaces = ["real"]`.
It computes the real-space matrix, applies the selected dataset's mask,
reports positivity and plots the computed components and supplied total.
Set `boosts = [1, 2]` to add the numerical-refinement comparison.

The **See the 1h, 2h, 3h and 4h matter trispectra** section can be run
right after initialization, before computing the full covariance.
It plots the diagonal matter trispectrum at `halo_redshift = 0.5`, with
the two-halo term combining its 1+3 and 2+2 partitions. Both partitions
and all sampled wavenumber pairs remain available as notebook arrays.
These are matter terms before survey projection; G and SSC are separate.

- **Table 1.** Files that the notebook writes.

  | Output in `covariance/` | Contents |
  | --- | --- |
  | `forecast_real.npz` | Full computed G, SSC, cNG, total, ordering and settings. |
  | `forecast_fourier.npz` | The same for the Fourier-space companion, when `spaces` includes `"fourier"`. |
  | `forecast_likelihood_selection.npz` | Cut components, supplied total, the entry indices before cuts and probe labels. |
  | `forecast_camb.npz` | CAMB tables used by the real-space calculation. |

Rerunning the final cell replaces the output files of Table 1.

> [!NOTE]
> The notebook assigns eight threads to CosmoLike's OpenMP loops and
> one thread to BLAS. Change `ci.set_omp_threads(n=8)` in the notebook
> if fewer cores are available. Run one calculation at a time when
> measuring execution time.

> [!TIP]
> To inspect the forecast inputs before running CAMB, see
> [which survey the example uses](#survey).

# Changing the covariance accuracy <a name="accuracy"></a>

We assume users have built the covariance interface as in
[Building the covariance interface](#build), use Bash, and are in
`cocoa/Cocoa`.

**Step :one:**: activate Cocoa's private Python environment.

    source start_cocoa.sh

**Step :two:**: start Jupyter and open
`projects/lsst_y1/EXAMPLE_EVALUATE_COVARIANCE.ipynb`.

    jupyter notebook --no-browser --port=8888

**Step :three:**: set the first calculation's accuracy in its configuration cell.

```python
boosts = [1, 2]
settings = survey.configuration(accuracy_boost=boosts[0])
```

The notebook loads the numerical baseline from [`default.yaml`](default.yaml).
The controls of [The three accuracy controls](#accuracy_controls) refine
different parts of the calculation.

**Step :four:**: choose which values to compare in the refinement cell.

```python
boosts = [1, 2, 4]
```

For the more expensive comparison, include boost 8:

```python
boosts = [1, 2, 4, 8]
```

**Step :five:**: restart the kernel and run all cells.

The calculation keeps the cosmology, galaxy distributions, noise, angular
bins and Fourier-band endpoints fixed. Only the covariance accuracy changes.
The highest boost in the comparison supplies the reference matrix for the
difference plots and variance-ratio table.

> [!NOTE]
> A larger boost is a numerical resolution, not a guaranteed survey
> accuracy. Boost 1 uses the project baseline. Boost 8 uses more modes and
> table samples and can require substantially more memory and time.
> See [how to check convergence](#convergence).

## The three accuracy controls <a name="accuracy_controls"></a>

**Interpolation and cutoffs: `accuracy_boost`**

Allowed values are 1, 2, 4 and 8. The boost raises covariance multipole
cutoffs and refines the non-Gaussian, lensing-window and shared core tables.
CAMB and ordinary data-vector accuracy settings are unchanged.

The boost multiplies the base refinement factors: factors 2 and 3 become
4 and 6 at boost 2. Saved settings record both the base controls and the
resulting grids.

**Numerical integration: `integration_accuracy`**

`integration_accuracy` sets the integration points independently of
`accuracy_boost`. Wide angular bins are divided into panels to resolve
high-multipole oscillations. Levels run from 0 to 7; the
[accuracy FAQ](#accuracy-settings) lists the rules and node counts.

Two optional covariance keys override the global level independently.
`integration_accuracy_limber` sets one radial rule for all Gaussian field
pairs, including the Limber terms at low multipoles.
`integration_accuracy_halo` sets the SSC and cNG radial, halo-mass and
tree-angle integration levels, including the low-mass tail. Both use
the integer levels in Table 6. Omitting a key inherits `integration_accuracy`.
Neither override changes the angular-bin rule or the FFTLog distance grid.

For example, the following covariance block refines the Gaussian and
halo integrations by different amounts. It keeps angular-bin averages
at the base level.

```yaml
covariance:
  integration_accuracy: 0
  integration_accuracy_limber: 2
  integration_accuracy_halo: 1
```

To change integration accuracy while keeping interpolation fixed:

```python
settings = survey.configuration(
    accuracy_boost=1,
    integration_accuracy=1,
)
```

Compare the level-1 result with level 0. For a convergence scan:

- Compare the default with the highest completed level.
- Check that the last refinement is small.
- Keep interpolation settings fixed; test them separately.

A scan to level 4 includes levels 2, 3 and 4: compare the default with
level 4 and inspect the last refinement, from level 3 to level 4.

**Matter-power sampling: `power_accuracyboost`**

The default factor of 8 refines all three matter-power tables. From the
1,500 CAMB samples, the resulting grids are:

- **Table 2.** Matter-power samples at each global boost.

  | Global `accuracy_boost` | Wavenumber samples per table |
  |---|---:|
  | 1 | 11,993 |
  | 2 | 23,985 |

The finer grid keeps every boost-1 node. Natural cubic interpolation
prepares these tables once; the C calculations use linear lookups. The
finer grid reduces interpolation errors that cancellation in the four-halo
trispectrum amplifies.

> [!NOTE]
> The notebook reinitializes inputs for each boost. Custom scripts must
> also reinitialize after changing the settings.

# Reading the figures <a name="figures"></a>

- **Table 3.** The notebook figures.

  | Figure | What it shows |
  | --- | --- |
  | Split-triangle correlation matrix | Compare the generated real-space covariance, drawn above the diagonal, with the supplied likelihood covariance, drawn below it, after the same cuts. Index 0 sits at the bottom left, so the title's "Lower" and "Upper" name matrix triangles (row > column and row < column), not screen positions. Each uses its own diagonal normalization. |
  | G, SSC and cNG maps and histograms | Compare each component after normalization by the total diagonal variances. |
  | Halo trispectrum diagonal | See 1h, combined 2h, 3h, 4h and their sum at a chosen redshift, before survey projection. The signed axis keeps negative terms. |
  | Error changes | With multiple boosts, compare first-source-bin standard deviations with the highest tested boost, in percent, for the real-space measurement. |
  | Generalized-mode report | Bound variance changes over every linear combination of measurements. |

The correlation comparison follows the layout of
[Friedrich et al. (2021), Fig. 6](https://arxiv.org/abs/2012.08568).
The component maps and histogram adapt
[Barreira, Krause & Schmidt (2018), Fig. 1](https://arxiv.org/abs/1807.04266).
The notebook figures show the notebook's calculation, not data from the
papers.

Negative correlations remain visible. A grey cell in an element-ratio
map means its denominator is zero or too small for the selected cutoff.
The component titles count undefined plotting ratios, not entries removed
by the likelihood mask. No plot clips eigenvalues or adjusts the covariance.

# Running the tests <a name="tests"></a>

The covariance tests check covariance algebra, quadrature, thread
repeatability and the notebook helpers. They need the covariance build of
[Building the covariance interface](#build).

The [covariance test guide](../tests/covariance/README.md) gives the
command and describes each check. The
[tests guide](../tests/README.md#running_tests) runs the data-vector tests,
which compare likelihood predictions with the stored references, and then
the covariance tests.

# Files <a name="files"></a>

- **Table 4.** Covariance files and shared code.

  | File or folder | Purpose |
  | --- | --- |
  | [EXAMPLE_EVALUATE_COVARIANCE.ipynb](../EXAMPLE_EVALUATE_COVARIANCE.ipynb) | Run, refine and plot real/Fourier G, SSC and cNG matrices. |
  | [lsst_y1_covariance.py](lsst_y1_covariance.py) | Specify survey inputs, initialize this project's interface and call the shared calculation. |
  | [Shared covariance package](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/cosmolike_notebook_utils/covariance/README.md) | Reuse integration preparation, Gaussian assembly, halo inputs, accuracy settings and diagnostics. |
  | [Shared plotting script](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/cosmolike_notebook_utils/plot_covariances.py) | Plot covariance arrays from any project. |
  | [Covariance C files](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/cosmolike/covariances/README.md) | Read the physics and each compiled component's role. |

# Appendix <a name="appendix"></a>

## FAQ: Which accuracy settings are available? <a name="accuracy-settings"></a>

Baseline values come from [`default.yaml`](default.yaml). Override them in
the evaluate YAML's `covariance` block or pass them to `survey.configuration`.
Reinitialize notebook inputs after changing the settings.

- **Table 5.** Covariance accuracy controls and their baselines.

  | Control | Baseline | Purpose |
  |---|---:|---|
  | `accuracy_boost` | `1` | Overall table and cutoff refinement; 1, 2, 4 or 8. |
  | `integration_accuracy` | `0` | Independent quadrature level, 0 through 7. |
  | `integration_accuracy_limber` | inherited | One Gaussian radial level for every galaxy and shear pair. |
  | `integration_accuracy_halo` | inherited | Halo mass, radial projection and tree-angle level for SSC and cNG. |
  | `power_accuracyboost` | `8` | Subdivisions of input log-k intervals; multiplied by the global boost. |
  | `ell_max` | `100000` | Real-space transform cutoff; Fourier measurement bands stay fixed. |
  | `mask_ell_max` | `32768` | Survey-footprint spectrum cutoff. |
  | `ng_ell_intervals` | `127` | Base log-multipole intervals for non-Gaussian interpolation. |
  | `non_gaussian_accuracyboost` | `1` | Refinement of the non-Gaussian multipole grid. |
  | `window_accuracyboost` | `1` | Lensing-window interpolation refinement. |
  | `core_accuracyboost` | `1` | Shared core interpolation refinement for this calculation. |
  | `response_step` | `5e-05` | Half-width of the log-k response derivative; divided by the global boost. |
  | `nonlimber_lmax` | `1000` | Gaussian gg/gs non-Limber correction cutoff. |
  | `nonlimber_accuracyboost` | `1` | Gaussian non-Limber distance-grid refinement. |

- **Table 6.** Quadrature nodes at each `integration_accuracy` level.

  | `integration_accuracy` | Ordinary nodes per panel | Wynn-tail nodes per panel |
  |---|---:|---:|
  | 0 | 96 | 32 |
  | 1 | 128 | 64 |
  | 2 | 256 | 128 |
  | 3 | 512 | 256 |
  | 4 | 1024 | 512 |
  | 5 | 2048 | 1024 |
  | 6 | 4096 | 2048 |
  | 7 | 8192 | 4096 |

GSL's native allocator supplies one Gauss–Legendre rule over each
physical panel at every level, using its stored high-precision tables
where available and generating the rule otherwise. Generated rules are
single higher-order rules, not copies of a lower-order rule on
subintervals; their measured absolute polynomial-moment errors are
below $`4\times10^{-10}`$.

The default power refinement prepares 11,993 samples from 1,500 inputs for
linear, nonlinear and cold-matter power. It refines interpolation, not the
Boltzmann solution itself, and does not affect ordinary data-vector runs.
Thread counts are environment settings, not accuracy or YAML keys.

Compare G, SSC, cNG and total, including off-diagonal elements, positivity
and generalized variance ratios. Keep the cosmology, catalog and measured
bins fixed while testing one control at a time. Integration, interpolation,
cutoff and parameter-error convergence are separate questions.

## FAQ: Which survey does the example use? <a name="survey"></a>

The redshift files are `data/lsst_y1_lens.nz` and
`data/lsst_y1_source.nz`, relative to the project. Each has five
individually normalized bin distributions. Normalization describes the
redshift shape, not the number of galaxies in that bin.

The [LSST DESC Science Requirements Document](https://arxiv.org/abs/1809.01669)
(SRD) guides the example's total densities, area and per-component shape
dispersion. The equal allocation among five bins is an explicit forecast
assumption; it is not inferred from the normalized redshift columns.

- **Table 7.** Survey inputs of the covariance example.

  | Survey input | Example choice |
  | --- | --- |
  | Survey area | 12,300 square degrees |
  | Total lens density | 18 galaxies per square arcminute |
  | Lens density per bin | 3.6 galaxies per square arcminute |
  | Total source density | 10 galaxies per square arcminute |
  | Source density per bin | 2 galaxies per square arcminute |
  | Ellipticity dispersion per component | 0.26 |
  | Full real-space vector | 1,560 entries: 60 observable rows, each with 26 angles |
  | Fourier vector | 675 entries: 45 observable rows, each with 15 bands |
  | Fourier bands | Integer multipoles 30 through 6,000, with mode-count weights |
  | Angular bins | 26 logarithmic bins from 2.5 to 900 arcminutes |
  | Neutrino mass | Zero |
  | Intrinsic alignment | Zero |
  | Photo-z shifts | Zero |
  | Magnification | Zero |

The cosmology and remaining choices are written explicitly in
`lsst_y1_covariance.py`. They define a forecast; they are not the
parameters of the project's stored likelihood reference.

## FAQ: What does the calculation include? <a name="gaussian"></a>

For Gaussian fields, a four-point expectation separates into products
of two-point expectations. A covariance between measured spectra AB and
CD therefore needs AC, BD, AD and BC spectra, even if those crossed pairs
are excluded from the measured data vector. The example keeps the
complete field matrix before assembling the measured rows.

The Gaussian signal uses nonlinear matter power, adding a non-Limber
linear correction to galaxy clustering and galaxy–shear spectra. Shear–shear
spectra remain Limber. Spherical spin operators average these spectra over
each angular bin. The signal covariance uses the $`f_{\rm sky}`$
approximation: the full-sky covariance divided by the observed sky
fraction $`f_{\rm sky}`$.

Pure white noise extends to arbitrarily high multipoles. The calculation
replaces that infinite sum with the analytic pair-noise expression using
a spherical-cap footprint. Signal and mixed signal-noise terms keep
the finite multipole sum. A cap correction to noise pair counts does not
make the signal covariance an exact treatment of an irregular footprint.

Fourier bandpowers include pure noise inside the finite band sum. They
average the core spectra directly. Real-space means keep Cocoa's
extra source-leg factor for matching its angular-transform convention.
Each convention is applied consistently to G, SSC and cNG signal terms;
white noise receives neither source conversion.

SSC describes correlations induced by modes larger than the survey;
cNG describes the connected four-point contribution inside it.
The notebook computes both terms for every measured cross block. SSC
uses common shell responses before their weighted outer products; cNG
uses the 1-halo, 2-halo (1+3), 2-halo (2+2), 3-halo and 4-halo terms.
These are approximations, not a simulation calibration. See
[Krause & Eifler](https://arxiv.org/abs/1601.05779) and
[Takada & Hu](https://arxiv.org/abs/1302.6994) for the physical decomposition.

## FAQ: How can users check convergence? <a name="convergence"></a>

Compare successive boosts with the same physical inputs. The notebook
prints the largest departure of the generalized covariance eigenvalues
from one. They solve

```math
C_b v = \lambda C_{\rm ref} v.
```

Here $`C_b`$ is the covariance at boost $`b`$, $`C_{\rm ref}`$ the
reference covariance at the highest boost, and $`\lambda`$ and $`v`$ an
eigenvalue and its eigenvector. The smallest and largest eigenvalues bound
the variance ratio for any linear combination of measurements. The
generalized eigenvalues check coupled directions that a diagonal comparison
alone can miss. Raw largest covariance eigenvalues do not identify the most
informative cosmological modes.

Every total matrix must have nonnegative variance in every direction;
an invertible total must be positive definite. A positive diagonal alone
is insufficient. The notebook reports eigenvalues without repairing them.

The reference boost is only the highest resolution tested. Establish its
stability with further refinement, then assess marginalized parameter
errors and the Fisher Figure of Merit for the intended survey. The
likelihood's data-vector $`\lvert\Delta\chi^2\rvert<0.2`$ rule is not a
covariance convergence requirement.

## FAQ: How can users reuse the calculation? <a name="reuse"></a>

A project supplies its own initialized interface, redshift files, survey
numbers and physical choices. The shared Python package prepares arrays
and asks the covariance C components to perform the integration and
projection. Copy the small survey adapter, not those algorithms.

Other project interfaces must link the same covariance sources before
running these examples. Cluster observables need their own physical
model; changing the number of galaxy bins does not create a cluster
covariance.

Rectangular projection inputs let Python request matrix subblocks.
The C routines use OpenMP inside one process and never start MPI work.
A Python driver could distribute the subblocks over processes and still
keep all cross correlations in the assembled matrix; `compute_covariance.py`
does not do so yet.

## Choosing the Gaussian spectra <a name="gaussian_spectra"></a>

The `gaussian` block selects the physics used in Gaussian covariance.
`nonlimber: true` keeps radial mode coupling for every galaxy–galaxy and
galaxy–shear pair, including internal crosses excluded from the data vector.
Shear–shear spectra remain Limber.

For example, to include a constant NLA amplitude of 0.6 in every source bin:

```yaml
covariance:
  space: real
  accuracy_boost: 1
  integration_accuracy: 0
  gaussian:
    nonlimber: true
    ia: NLA
    A1: 0.6
```

The amplitude 0.6 is an illustrative choice. A list supplies one amplitude
per source bin. `ia: none` omits IA; `ia: TATT` also accepts `A2` and
`B_TA`, with the same scalar-or-per-bin convention. The core supplies their
standard growth dependence. These lists are bin amplitudes, not the
amplitude/slope pair used by some likelihood redshift-evolution models.

TATT returns E and B spectra. Real-space shear covariance includes both,
with the appropriate signs for xi+ and xi-. The Fourier example measures
E spectra. Non-Limber corrects the linear-alignment part of galaxy–shear;
higher-order TATT terms remain Limber.

**These options change Gaussian covariance only.** SSC and cNG use their
lensing-only Limber model without IA, and the SSC normalization uses the
same signal without IA. Their arrays are unchanged when these Gaussian
options change. They do not constitute a complete IA four-point model.

The notebook uses the same choices:

```python
settings = survey.configuration(
    gaussian={"nonlimber": True, "ia": "NLA", "A1": 0.6},
)
```

`nonlimber_lmax` in `default.yaml` controls the correction cutoff.
`nonlimber_accuracyboost` refines its logarithmic distance grid; the global
`accuracy_boost` refines that grid and the cutoff together. Radial nodes
remain nested. `integration_accuracy` independently selects GSL quadrature.
Refine the cutoff and distance sampling when assessing a survey's
covariance accuracy; numerical mode tests do not replace Fisher tests.

For the zero-IA galaxy/shear example, the default cutoff is 1,000
and the distance grid has 4,097 samples. Doubling both changed the
complete Gaussian covariance variance modes by at most 0.012% across real
and Fourier space. Both base and refined matrices were positive definite
with the specified catalog noise. Other numerical controls were held fixed
in this check.
