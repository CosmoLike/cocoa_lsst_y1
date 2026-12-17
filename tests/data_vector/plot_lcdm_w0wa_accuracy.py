"""Draw the saved ΛCDM and w0wa 3×2pt accuracy banks from their records.

One row per record: delta chi2 against the first plane's horizontal
coordinate, then one panel per --pairs plane ("x1:y1,x2:y2"; default
omegam:As_1e9,w:wa plus the intrinsic-alignment plane IA_PAIR). Fisher
contours of planes the records do not store come from the committed
Fisher summaries.

    python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_accuracy.py \\
      [--pairs omegam:As_1e9] [--w0wa-record PATH] [--output PATH]

The figure goes to --output (default projects/lsst_y1/chains/
plot_lcdm_w0wa_accuracy/lcdm_w0wa_accuracy.png); --output
projects/lsst_y1/tests/data_vector/w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png
redraws the published figure.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np

from test_w0wa_accuracy import (
    IA_PAIR,
    REFERENCE,
    TESTS,
    contours,
    figure_helpers,
    lcdm_record,
    record_planes,
    record_point_values,
    saved_record_contours,
)


HERE = Path(__file__).resolve().parent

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


import test_w0wa_accuracy as accuracy
from shared_test_units import w0wa_plot_accuracy as common


def fisher_contours(row, tokens):
    return common.fisher_contours(accuracy, row, tokens)


def draw(w0wa_path, output, pairs=None):
    return common.draw(accuracy, fisher_contours, w0wa_path, output, pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--w0wa-record', type=Path,
                        default=HERE / 'w0wa_accuracy/3x2pt/results.json')
    # the default figure goes to the project's chains/, which git does
    # not track; the published one changes only when --output names it
    parser.add_argument('--output', type=Path,
                        default=(HERE.parents[1] / 'chains' / 'plot_lcdm_w0wa_accuracy'
                                 / 'lcdm_w0wa_accuracy.png'),
                        help='Figure path (default chains/plot_lcdm_w0wa_accuracy/'
                             'lcdm_w0wa_accuracy.png in the project; w0wa_accuracy/'
                             '3x2pt/lcdm_w0wa_accuracy.png beside this script redraws '
                             'the published figure)')
    parser.add_argument('--pairs', default=None,
                        help='Parameter planes x:y,... (default omegam:As_1e9,w:wa, '
                             'planes the points of a record lack left out, then the '
                             'intrinsic-alignment plane IA_PAIR)')
    args = parser.parse_args()
    draw(args.w0wa_record, args.output, pairs=args.pairs)
