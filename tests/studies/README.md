# Optional n(z) reconstruction study

# Table of contents

1. [FAQ: What are optional studies?](#optional_studies)
2. [The survey figure](#the_survey_figure)
3. [Measured model-vector distances](#measured_model_vector_distances)
4. [Measured area accounting](#measured_area_accounting)
5. [Run the study](#run_study)

## :interrobang: FAQ: What are optional studies? <a name="optional_studies"></a>

Optional studies explore how numerical settings and modeling choices
affect predictions. They can be expensive, so they run separately from
the routine tests.

The shared guide to the n(z) reconstruction study is
the section "The n(z) reconstruction study" of the shared test units README
in the CosmoLike core. It gives the reconstruction definitions, the distance
metric, the area accounting, the figure construction and the run options.
This file records the LSST Y1 measurements.

The study compares four reconstructions of the same redshift histograms:

- the original cubic (`photoz_histogram_akima: 0`), a curve through the
  input bin centres followed by a natural cubic;
- the 3-, 5- and 7-point Akima reconstructions
  (`photoz_histogram_akima: 1` with `photoz_histogram_akima_factor: 3`,
  `5` or `7`).

## The survey figure <a name="the_survey_figure"></a>

- ![Four reconstructions of the LSST Y1 redshift histograms and the probability each moves between histogram cells](results/reconstructions.png)

  **Figure 1.** Left: the input histogram of source bin 5 at five
  neighbouring cells, with the original cubic and the 3-, 5- and 7-point
  Akima reconstructions. Right: for each of the five source (S) and five
  lens (L) distributions, the percent of probability that each
  reconstruction moves between input histogram cells.

## Measured model-vector distances <a name="measured_model_vector_distances"></a>

All four reconstructions use the stored NLA example point, the LSST Y1
histogram files, mask and supplied covariance, at the shared study settings:

    accuracyboost: 5
    integration_accuracy: 7

The distance is the shared guide's $`\Delta\chi^2`$ between the two
predicted data vectors; $`\Delta\chi^2 = 0.2`$ is the practical stability
threshold.

- **Table 1.** $`\Delta\chi^2`$ between two reconstructions at the study
  settings.

  | Original cubic vs 3-point Akima | 3-point vs 5-point Akima | 3-point vs 7-point Akima | 5-point vs 7-point Akima |
  |---:|---:|---:|---:|
  | 0.02 | $`9.8\times10^{-3}`$ | 0.02 | $`5.3\times10^{-3}`$ |

A second comparison changes only the accuracy settings. It compares the
original cubic at its YAML defaults,

    accuracyboost: 1
    integration_accuracy: 0

with the original cubic at the study settings. The two predictions differ
by $`\Delta\chi^2 = 2.2\times10^{-3}`$: numerical accuracy alone, without
changing the histogram interpretation.

## Measured area accounting <a name="measured_area_accounting"></a>

- **Table 2.** Total area of each reconstructed distribution and the largest
  probability that a reconstruction moves between input histogram cells.

  | Reconstruction | Total area, lowest to highest distribution | Largest redistributed probability |
  |---|---:|---:|
  | Original cubic | 0.99995–1 | 0.11% |
  | 3-point Akima | 1–1 | 0.048% |
  | 5-point Akima | 1–1 | 0.029% |
  | 7-point Akima | 1–1 | 0.021% |

## Run the study <a name="run_study"></a>

The environment setup, stage selection and accuracy options are in the
shared guide (the shared test units README in the CosmoLike core, section "Running the n(z)
reconstruction study").

We assume the cocoa environment is active, Cocoa is activated
(`source start_cocoa.sh`) and the current folder is `cocoa/Cocoa/`.

**Step :one:**: run the study. Choose one of the two commands.

- Run the study through pytest:

  ```bash
  python -m pytest projects/lsst_y1/tests/studies/study_nz_reconstruction.py -v -s
  ```

- Run the study and keep the results in a chosen folder:

  ```bash
  python projects/lsst_y1/tests/studies/study_nz_reconstruction.py \
    --output projects/lsst_y1/chains/nz_reconstruction
  ```

**Step :two:**: (optional) redraw Figure 1 from copies of the saved records,
without a cosmology calculation. The figure is `reconstructions.png` in
`chains/nz_reconstruction_redraw/`.

```bash
mkdir -p projects/lsst_y1/chains/nz_reconstruction_redraw
cp projects/lsst_y1/tests/studies/results/probability.json \
  projects/lsst_y1/tests/studies/results/probability.npz \
  projects/lsst_y1/chains/nz_reconstruction_redraw/
python \
  external_modules/code/cosmolike_core/cosmolike_notebook_utils/plot_nz_reconstruction.py \
  projects/lsst_y1/chains/nz_reconstruction_redraw
```

The [comparison record](results/comparison.json), the
[default settings](results/defaults.json), the
[refined settings and input fingerprints](results/refined.json), the
[area audit](results/probability.json) and their adjacent NPZ arrays hold
the measurements. Git LFS stores the inverse covariance once.
