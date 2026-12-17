"""Maintainer tool for replacing the frozen test reference.

These modes replace the inputs or predictions used by the tests.
Review the generated values before committing them.
The implementation lives in cosmolike_core/shared_test_units/freeze.py.

From Cocoa/ with the Cocoa environment active:
    python projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

Maintainer modes:
  --overwrite                     rebuild and pin the frozen reference
  --tatt-masks                    rewrite and pin per-mask descriptors
  --baryons                       regenerate and pin feedback vectors
  --refreeze EXAMPLE              refreeze one example from its declared source YAML
  --nmodels [EXAMPLE ...] [--mpi] compute stored N-models vectors
                                  (--changed-rows: changed points only)
  --nmodels-focused example2 [--mpi]  add the 25 focused reference vectors
  --write-focused-draws example2  draw and pin the focused point table
  --replace-nmodels-rows example2 replace broad rows outside SIGMA8_WINDOW
  --draw-nmodels-gaussians example2 draw Gaussian-prior columns
  --write-baseline-yamls          create the baseline copies once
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


if "__main__" == __name__:
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
        ),
    )
