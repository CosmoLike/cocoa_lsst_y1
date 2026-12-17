"""Check the frozen cosmic-shear, 3×2pt and 2×2pt likelihood examples.

Each class evaluates one frozen example (tests/frozen/), with NLA and
with TATT, and runs two checks per model:

  - chi2 test: the chi2 at the frozen fiducial must lie within
    CHI2_TOLERANCE (0.2) of the stored reference chi2;
  - race test: the fiducial evaluated fresh and as the 10th of 10
    cosmologies in one process must agree within RACE_TOLERANCE (1e-4).

Why: the chi2 test catches a change of the code or of the inputs that
moves the likelihood; the race test catches state that one evaluation
leaves for the next, such as a cache that is not rebuilt or a race
between OpenMP threads. A failure prints both chi2 values and the
tolerance.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_examples.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# Unit tests 1-4: the cosmic-shear likelihood (lsst_y1.cosmic_shear) on the
# frozen copy of example1 (see cocoa_test_utils):
#   1. chi2 at the frozen fiducial within CHI2_TOLERANCE of the reference;
#   2. race check: the fiducial fresh and as the 10th of 10 cosmologies
#      must agree to RACE_TOLERANCE;
#   3. test 1 with TATT (LSST_A2_1 = 0.05, LSST_BTA_1 = 0.05,
#      LSST_A2_2 = -1.51541);
#   4. test 2 with TATT.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_examples.py

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line, up
# to the IA model: the factory appends ", NLA)" or ", TATT)", which closes
# the parenthesis.
TestExample1CosmicShear = u.example_suite(
    u,
    name="TestExample1CosmicShear",
    example="example1",
    label="example1 (cosmic shear",
    numbers=("1", "2"),
    tatt_numbers=("3", "4"),
)


# Unit tests 5-8: the 3x2pt likelihood (lsst_y1.combo_3x2pt) on the frozen
# copy of example2; the same four checks as tests 1-4.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; the label opens every report line.
TestExample2ThreeXTwo = u.example_suite(
    u,
    name="TestExample2ThreeXTwo",
    example="example2",
    label="example2 (3x2pt",
    numbers=("5", "6"),
    tatt_numbers=("7", "8"),
)


# Unit tests 11-14: the 2x2pt likelihood (lsst_y1.combo_2x2pt) on example2's
# frozen configuration with the likelihood renamed; the same four checks as
# tests 1-4.

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the chi2 + race test class for one frozen example; assigning its
# return value to the usual module-level name is what makes pytest
# collect it here, under the original test class names. The numbers name the
# methods and the printed reports; an x prefix only keeps unittest's
# alphabetical method ordering aligned with the numbering and drops out of
# the reports. The label opens every report line, up to the IA model, so
# the factory closes its parenthesis.
TestExample2TwoXTwo = u.example_suite(
    u,
    name="TestExample2TwoXTwo",
    example="example2_2x2pt",
    label="example2 (2x2pt",
    numbers=("x11", "x12"),
    tatt_numbers=("x13", "x14"),
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
