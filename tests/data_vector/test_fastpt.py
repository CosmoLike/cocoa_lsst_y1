"""Compare CFASTPT and Python FAST-PT: the one-loop galaxy-bias and TATT tables.

TATT intrinsic alignment and the one-loop galaxy bias need
perturbation-theory integrals, computed by FAST-PT. Two codes compute
them: CFASTPT, in C (IA_code: 0, the default of every likelihood), and
the Python FAST-PT theory block (IA_code: 1), which serves as an
independent check of the C code. Tests 9 and 10 check that the Python
route reproduces its own frozen reference chi2; tests 15-17 score Python
FAST-PT against CFASTPT at 30 points (the comment block below gives the
details).

A failure prints the point and the delta chi2: the two codes no longer
give the same likelihood, or the Python route moved from its reference.
The runs at FASTPT_HIGH_SETTINGS are reported only.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_fastpt.py
"""

import os
from pathlib import Path

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.fastpt_kernels import fastpt_kernel_parity_suite


# Unit tests 9, 10, and 15-17: the TATT terms computed with Python FAST-PT.
#
# TATT needs perturbation-theory integrals from cfastpt (C, IA_code: 0, the
# default) or the Python FAST-PT theory block (IA_code: 1).
#    9, 10. example1 and example2 at the frozen TATT point with FASTPT: chi2
#           within CHI2_TOLERANCE of its own frozen reference; the
#           FASTPT-minus-CFASTPT difference is printed.
#   15-17. example1, example2 and example2_2x2pt: the 30 points of
#           FASTPT_COMPARISON_POINTS with cfastpt, FASTPT at
#           FASTPT_LOW_SETTINGS (pass rule: delta chi2 against cfastpt) and
#           FASTPT at FASTPT_HIGH_SETTINGS (advisory), each in its own
#           subprocess. --high=1 repeats them at the pushed settings;
#           --mask selects the scale cuts (see conftest.py).
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_fastpt.py \
#         -k "TestCfastptVsFastptSweep or TestFastptTatt" [--high=1] [--mask=ones]

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
# Each case is (method name, test number, example, report label); a sweep
# label stops before the IA model, which the factory appends.
TestFastptTatt = u.fastpt_reference_suite(
    u,
    name="TestFastptTatt",
    cases=(
        (
            'test_9_fastpt_example1_tatt',
            9,
            'example1',
            'example1 (cosmic shear, TATT+FASTPT) chi2 vs frozen reference',
        ),
        (
            'test_x10_fastpt_example2_tatt',
            10,
            'example2',
            'example2 (3x2pt, TATT+FASTPT) chi2 vs frozen reference',
        ),
    ),
)

TestCfastptVsFastptSweep = u.fastpt_sweep_suite(
    u,
    name="TestCfastptVsFastptSweep",
    cases=(
        (
            'test_x15_cfastpt_vs_fastpt_sweep',
            15,
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_x16_cfastpt_vs_fastpt_sweep_3x2pt',
            16,
            'example2',
            'example2 (3x2pt',
        ),
        (
            'test_x17_cfastpt_vs_fastpt_sweep_2x2pt',
            17,
            'example2_2x2pt',
            'example2_2x2pt (2x2pt',
        ),
    ),
)

# Compare the unprojected spectra on identical linear-power inputs.
TestFastptKernelParity = fastpt_kernel_parity_suite(Path(__file__).resolve().parents[2].name)
