"""Score the postprocessing setting of Table 1 as one setting.

The postprocessing column of Table 1 joins two scans: the CosmoLike keys of
the selected row of the CosmoLike postprocessing scan and the CAMB keys of
the "high" candidate of the w0wa scan, with lAccuracyBoost from the
broad-prior postprocessing choice. It must be at least as strict as the
LCDM postprocessing setting in every key. This script scores it at the 25
broad and 25 focused w0wa points with
delta chi2 = (d - d_finer)^T C^-1 (d - d_finer) against the stored "finer"
reference (it never recomputes a reference), and times the MCMC setting
at the broad points for the time ratios (reported only). With --mpi,
each broad point stays on one rank for both measurements.

The default record is chains/score_w0wa_table1_post/<probe>/table1_postprocessing.txt.

To run (from Cocoa/, start_cocoa.sh sourced, OMP_NUM_THREADS set):

    python projects/lsst_y1/tests/data_vector/score_w0wa_table1_post.py --probe shear
    python projects/lsst_y1/tests/data_vector/score_w0wa_table1_post.py --probe 3x2pt

The current w0wa measurements and preflight receipt must match first.
--dry-run builds the
setting, checks the receipt and looks up the references; it writes
nothing. --reuse-rows-from OLD_TABLE keeps the rows of unchanged broad
points.
"""

from test_w0wa_accuracy import accuracy_driver as accuracy
from shared_test_units import w0wa_scoring as common

ROW_KEYS = common.ROW_KEYS
table1_setting = common.table1_setting
row_explanation = common.standard_row_explanation


def summary(distance):
    return common.summary(accuracy, distance)


old_record_rows = common.old_record_rows


def measure_table(probe, points, evaluated, setting, baseline, work, mpi_comm):
    return common.measure_table(accuracy, probe, points, evaluated, setting,
                                baseline, work, mpi_comm)


def score(probe, output_root, work_root, dry_run, old_table=None, mpi_comm=None,
          records_root=None):
    return common.score(accuracy, __file__, "lsst_y1", table1_setting,
                        row_explanation,
                        probe, output_root, work_root, dry_run, old_table,
                        mpi_comm, records_root=records_root)


if __name__ == "__main__":
    common.main(accuracy=accuracy, score=score)
