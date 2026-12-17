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
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]
                       / "external_modules/code/cosmolike_core"))
from shared_test_units.plot_style import configure_plotting

configure_plotting()


HERE = Path(__file__).resolve().parent


from test_w0wa_accuracy import accuracy_driver as accuracy
from shared_test_units import plot_accuracy_and_points as common


def fisher_contours(
    row,  # zero for LCDM, one for varying dark energy
    tokens,  # the two parameter names
):
    """Project the survey Fisher matrix onto the requested parameter plane."""
    return common.fisher_contours(accuracy, row, tokens)


def draw(
    w0wa_path,  # saved results of this survey
    output,  # figure path
    pairs=None,  # optional list of parameter planes
):
    """Draw both models using the same survey-specific contour reader."""
    return common.draw_w0wa(accuracy, fisher_contours, w0wa_path, output, pairs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--w0wa-record', type=Path,
                        default=accuracy.records_for(
                            '3x2pt', 'results.json') / '3x2pt/results.json')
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
