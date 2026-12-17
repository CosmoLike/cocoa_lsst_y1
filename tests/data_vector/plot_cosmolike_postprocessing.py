"""Plot the CosmoLike postprocessing scan of both w0wa probes.

It draws one figure per probe from
w0wa_accuracy/<probe>/cosmolike_postprocessing.json alone (written by
test_w0wa_accuracy.py --cosmolike-postprocessing). Each section of rows
has a delta chi2 panel (largest and median over the broad points; dashed
line = 0.2) and a time panel (relative to the MCMC setting); a gray band
marks the selected row.

    python projects/lsst_y1/tests/data_vector/plot_cosmolike_postprocessing.py \\
      [--records FOLDER] [--output FOLDER]

--records defaults to w0wa_accuracy next to this script; the figures go to
--output/cosmolike_postprocessing_<probe>.png and .pdf (default
projects/lsst_y1/chains/plot_cosmolike_postprocessing). To redraw the
published figures:

    python projects/lsst_y1/tests/data_vector/plot_cosmolike_postprocessing.py \\
      --output projects/lsst_y1/tests/data_vector/w0wa_accuracy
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

from argparse import ArgumentParser
from shared_test_units.postprocessing_plot import load, plot, plot_probe, tick_label

RECORDS = Path(__file__).resolve().with_name("w0wa_accuracy")
# The default folder of the figures, in the project's chains/ (git does
# not track it); --output names the published folder to redraw those.
OUTPUT = Path(__file__).resolve().parents[2] / "chains" / "plot_cosmolike_postprocessing"

if "__main__" == __name__:
    parser = ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--records", type=Path, default=RECORDS,
                        help="folder of <probe>/cosmolike_postprocessing.json "
                             "(default w0wa_accuracy next to this script)")
    parser.add_argument("--output", type=Path, default=OUTPUT,
                        help="folder of the figure (default chains/"
                             "plot_cosmolike_postprocessing in the project; "
                             "tests/data_vector/w0wa_accuracy redraws the "
                             "published figures)")
    args = parser.parse_args()
    plot(args.records, args.output)
    print(f"wrote {args.output}/cosmolike_postprocessing_<probe>.png and .pdf")
