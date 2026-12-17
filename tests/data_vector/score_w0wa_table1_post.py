"""Score the postprocessing setting of Table 1 as one setting.

The postprocessing column of Table 1 joins two scans: the CosmoLike keys of
the selected row of the CosmoLike postprocessing scan and the CAMB keys of
the "high" candidate of the w0wa scan. It must be at least as strict as the
LCDM postprocessing setting in every key. This script scores it at the 25
broad and 25 focused w0wa points with
delta chi2 = (d - d_finer)^T C^-1 (d - d_finer) against the stored "finer"
reference (it never recomputes a reference), and times the MCMC setting
at the broad points for the time ratios (reported only). With --mpi,
each broad point stays on one rank for both measurements.

Output: w0wa_accuracy/<probe>/table1_postprocessing.txt.

To run (from Cocoa/, start_cocoa.sh sourced, OMP_NUM_THREADS set):

    python projects/lsst_y1/tests/data_vector/score_w0wa_table1_post.py --probe shear
    python projects/lsst_y1/tests/data_vector/score_w0wa_table1_post.py --probe 3x2pt

The preflight receipt of the probe must match first. --dry-run builds the
setting, checks the receipt and looks up the references; it writes
nothing. --reuse-rows-from OLD_TABLE keeps the rows of unchanged broad
points.
"""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np

import test_w0wa_accuracy as accuracy

# The keys taken from the selected row of the CosmoLike postprocessing
# scan: the four integration keys, the non-Limber cap and both early exits
# (the 3x2pt row may keep the MCMC cap and exits, or raise the cap).
ROW_KEYS = ("integration_accuracy", "integration_accuracy_ss",
            "integration_accuracy_gs", "integration_accuracy_gg",
            "lmax_nonlimber", "nonlimber_tolerance_gg",
            "nonlimber_tolerance_gs")


from shared_test_units import w0wa_table1_post as common

ROW_KEYS = common.ROW_KEYS
table1_setting = common.table1_setting
row_explanation = common.standard_row_explanation

def summary(distance):
    return common.summary(accuracy, distance)


old_record_rows = common.old_record_rows


def measure_table(probe, points, evaluated, setting, baseline, work, mpi_comm):
    return common.measure_table(accuracy, probe, points, evaluated, setting,
                                baseline, work, mpi_comm)


def score(probe, output_root, work_root, dry_run, old_table=None, mpi_comm=None):
    return common.score(accuracy, __file__, "lsst_y1", table1_setting,
                        row_explanation,
                        probe, output_root, work_root, dry_run, old_table,
                        mpi_comm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path, default=accuracy.OUTPUT)
    parser.add_argument("--work", type=Path, default=accuracy.WORK,
                        help="Evaluation files under the run or chains/w0wa_accuracy")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build the setting and look up the references only")
    parser.add_argument("--reuse-rows-from", type=Path, default=None,
                        help="previous broad bank (prior_25.txt): keep the rows of the "
                             "existing record whose point is unchanged")
    parser.add_argument("--mpi", action="store_true",
                        help="Share postprocessing points across MPI ranks")
    arguments = parser.parse_args()
    comm = None
    # Without --mpi, a run under mpirun stops: the launchers of Open MPI,
    # MPICH, PMIx and MVAPICH set one of the variables below, and any() is
    # True when one of them counts more than one process.
    if arguments.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    elif any(1 < int(os.environ.get(key, "1")) for key in (
            "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE")):
        parser.error("Use --mpi when launching the Table 1 check on multiple ranks")
    score(
        probe=arguments.probe,
        output_root=arguments.output,
        work_root=arguments.work,
        dry_run=arguments.dry_run,
        old_table=arguments.reuse_rows_from,
        mpi_comm=comm,
    )
