"""Draw the 75 points of the N-random-models check.

One triangle shows the 25 broad, 25 held and 25 focused draws over the
68% and 95% regions of the LCDM Fisher matrix of the focused draws, with
the prior exclusions shaded. Every broad and held draw lies in the sigma8
window of the table (its CAMB sigma8 column); a draw outside it would be
marked with a black cross.
Inputs under tests/ (or the run's copy under run_end_to_end.sh):
nmodels_points_example2.npz, nmodels_focused_example2.npz and
fisher_reference/benchmark.yaml.

Output: nmodels_points.png in --output (default
projects/lsst_y1/chains/plot_nmodels_points/). From the Cocoa/ folder,
cocoa environment active:

    python projects/lsst_y1/tests/data_vector/plot_nmodels_points.py

To redraw the published figure in tests/data_vector/figures:

    python projects/lsst_y1/tests/data_vector/plot_nmodels_points.py \\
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

from plot_test_points import tests_input
from shared_test_units.point_plots import nmodels_points

OUTPUT = SCRIPT.parents[2] / "chains" / "plot_nmodels_points"


def main(output):
    """Draw the N-models points of this run."""
    nmodels_points(output=output, tests_input=tests_input)


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of nmodels_points.png (default chains/plot_nmodels_points "
             "in the project; tests/data_vector/figures redraws the published "
             "figure)",
    )
    args = parser.parse_args()
    main(output=args.output)
