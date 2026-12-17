"""Plot the CosmoLike postprocessing scan of both w0wa probes.

It draws one figure per probe from
w0wa_accuracy/<probe>/cosmolike_postprocessing.json alone (written by
test_w0wa_accuracy.py --cosmolike-postprocessing). Each section of rows
has a delta chi2 panel (largest and median over the broad points; dashed
line = 0.2) and a time panel (relative to the MCMC setting); a gray band
marks the selected row.

    python projects/lsst_y1/tests/data_vector/plot_cosmolike_postprocessing.py \\
      [--records FOLDER] [--output FOLDER]
The input defaults to the active run, the two complete scans in
chains/test_w0wa_accuracy, or the published records. Figures go to
chains/plot_cosmolike_postprocessing by default.
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

from shared_test_units.plot_style import configure_plotting

configure_plotting()

from shared_test_units.plot_accuracy_and_points import load, main, plot, plot_probe, tick_label


if __name__ == "__main__":
    main(SCRIPT)
