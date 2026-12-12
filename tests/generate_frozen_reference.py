"""Maintainer tool: (re)create the frozen state the unit tests run on.

It redefines what the tests protect, so it refuses to run without
--overwrite; review the printed chi2 values before committing. The
machinery is cosmolike_core/shared_test_units/freeze.py (freeze_main).

Usage (from Cocoa/, start_cocoa.sh sourced):
    python ./projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

Modes on an existing frozen state (each verifies, then re-pins it):
  --tatt-masks                    rewrite the per-mask descriptors
  --baryons                       regenerate the feedback vectors
  --refreeze EXAMPLE              refreeze one example from its baseline yaml
  --nmodels [EXAMPLE ...] [--mpi] compute the pushed N-models vectors
                                  (different fixed rows on each MPI rank)
                                  (--changed-rows: changed points only)
  --nmodels-focused example2      add the 25 focused pushed vectors (--mpi)
  --write-focused-draws example2  draw and pin the 25 focused rows (no model)
  --replay-focused-draws example2 reproduce those rows (no model)
  --replace-nmodels-rows example2 redraw broad rows outside SIGMA8_WINDOW
  --draw-nmodels-gaussians example2  draw the Gaussian-prior columns
  --plot-nmodels example2 --output PNG  redraw the accuracy figure
Baseline-yaml modes (never touch frozen/):
  --write-baseline-yamls          create the first copies, once
  --check-baseline-yamls          fail on a missing copy or option, report
  --report-baseline-yamls         the report only ([--report-output FILE])
"""

import os

# The references must be produced under the same OpenMP thread count
# the tests enforce, and before any cobaya/cosmolike import.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

# __file__ is this script's own path; insert(0, ...) puts the tests/
# folder first on the module search path, so the import below finds
# the shim no matter where the script was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u

# The data vectors --overwrite regenerates:
# {descriptor dataset: (generating example, TATT flag)}.
VECTORS = {u.TATT_DATASET: ("example2", True)}

# The --mask reruns of the comparison sweeps read one frozen TATT
# dataset descriptor per scale-cut mask: identical to the base TATT
# descriptor except for its mask_file line (the entries of
# cocoa_test_utils.FASTPT_MASK_DATASETS). variant -> (base, mask).
TATT_MASK_VARIANTS = {
    "tatt_lsst_y1_M2.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M2_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M3.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M3_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M4.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M4_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M5.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M5_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M6.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M6_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_ones.dataset": ("tatt_lsst_y1.dataset", "ones.mask"),
}


# the modes of the baseline yamls run before freeze_main, so they
# never reach its --overwrite path
BASELINE_MODES = (
    "--write-baseline-yamls",
    "--check-baseline-yamls",
    "--report-baseline-yamls",
)


if "__main__" == __name__:
    for mode in BASELINE_MODES:
        if mode in sys.argv:
            sys.exit(u.baseline_main(u=u, argv=sys.argv[1:]))
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
        ),
    )
