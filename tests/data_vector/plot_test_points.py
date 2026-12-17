"""Draw the test points of the native integration checks.

For each probe (cosmic shear lower triangle, 3x2pt upper) the 25 focused
and 25 broad points over the 68% and 95% Fisher regions of the focused
draws. Every broad point was drawn with 0.6 <= sigma8 <= 1 (CAMB), as the
legend says. No sigma8 region is shaded: sigma8 depends on more
parameters than a panel shows, so a region drawn with the others held
at the Fisher center would cover points whose own sigma8 is inside the
window.
  - test_points.png (Lambda-CDM): from
    tests/fisher_reference/lcdm_forecast/focused_native_<probe>.npz and
    tests/fisher_reference/3x2pt/prior_25_joint.txt;
  - test_points_w0wa.png: from tests/fisher_reference/mcmc_w0wa/.

Both go to --output (default projects/lsst_y1/chains/plot_test_points/).
Under run_end_to_end.sh the tables come from the run's copy of tests/.
From the Cocoa/ folder, cocoa environment active:

    python projects/lsst_y1/tests/data_vector/plot_test_points.py

To redraw the published figures in tests/data_vector/figures:

    python projects/lsst_y1/tests/data_vector/plot_test_points.py \\
        --output projects/lsst_y1/tests/data_vector/figures
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

import matplotlib

matplotlib.use("Agg")
# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'

import os
from shared_test_units.baseline_yamls import test_input
from shared_test_units.point_plots import (
    EXCLUDED_COLOR, SIGMA8_WINDOW, allowed_region, draw, sigma8_window_text,
)

OUTPUT = SCRIPT.parents[2] / "chains" / "plot_test_points"


def tests_input(relative):
    """Prefer the run's copy of a point table when drawing a run."""
    return test_input(tests_dir=str(SCRIPT.parents[1]), relative=relative)


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of the two figures (default chains/plot_test_points in "
             "the project; tests/data_vector/figures redraws the published "
             "figures)",
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    # Figure 1: the Lambda-CDM native check; both triangles take the 3x2pt
    # broad points, which every likelihood of the check evaluates
    # (the run's copy of fisher_reference/ in a run of run_end_to_end.sh)
    fisher = tests_input("fisher_reference")
    lcdm = os.path.join(fisher, "lcdm_forecast")
    draw(shear_folder=fisher,
         joint_folder=os.path.join(fisher, "3x2pt"),
         output=os.path.join(args.output, "test_points.png"),
         focused_tables=(os.path.join(lcdm, "focused_native_shear.npz"),
                         os.path.join(lcdm, "focused_native_3x2pt.npz")))
    # the w0waCDM checks: the points of the w0wa examples over the w0wa
    # Fisher regions (fisher_reference/mcmc_w0wa/; broad table prior_25.txt)
    draw(shear_folder=os.path.join(fisher, "mcmc_w0wa", "shear"),
         joint_folder=os.path.join(fisher, "mcmc_w0wa", "3x2pt"),
         output=os.path.join(args.output, "test_points_w0wa.png"),
         broad_table="prior_25.txt")
