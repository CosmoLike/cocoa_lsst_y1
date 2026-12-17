"""Draw the points of the non-Limber checks in LCDM.

Two figures in the style of Figure 1 (one triangle, prior exclusions
shaded; no sigma8 region, see plot_test_points.py):
  - nonlimber_bias_points.png: the 25 broad and 25 focused draws of the
    low-rank clustering study (figures/nonlimber_bias250/), over its
    Fisher regions, with the second-order biases of the first and last
    lens bins;
  - nonlimber_tolerance_points.png: the N-random-models points and the
    three boundary points of the joint refinement, over the LCDM 3x2pt
    Fisher regions.

Both go to --output (default projects/lsst_y1/chains/plot_nonlimber_points/).
Under run_end_to_end.sh the inputs come from the run's copy of tests/.
From the Cocoa/ folder, cocoa environment active:

    python projects/lsst_y1/tests/data_vector/plot_nonlimber_points.py

To redraw the published figures in tests/data_vector/figures:

    python projects/lsst_y1/tests/data_vector/plot_nonlimber_points.py \\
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
from plot_test_points import tests_input
from shared_test_units import point_plots

OUTPUT = SCRIPT.parents[2] / "chains" / "plot_nonlimber_points"


def bias_points(output):
    """Draw the quadratic-bias checks for the first and last lens bins."""
    point_plots.bias_points(
        output=output, tests_input=tests_input,
        bias_folder="nonlimber_bias250", last_bin=5,
    )


def tolerance_points(output):
    """Draw the non-Limber tolerance points with this survey's boundary rule."""
    point_plots.tolerance_points(
        output=output, tests_input=tests_input, tests=SCRIPT.parents[1],
        allow_redraw=False,
    )


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of the two figures (default chains/plot_nonlimber_points "
             "in the project; tests/data_vector/figures redraws the published "
             "figures)",
    )
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    bias_points(output=args.output)
    tolerance_points(output=args.output)
