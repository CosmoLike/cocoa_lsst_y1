"""Check cache invalidation and restoration after changes of likelihood state.

CosmoLike keeps the results of its expensive stages in cached tables and
recomputes a stage only when one of its inputs changes. Two classes test
that rule in one process, each documented below:

  - TestCacheConsistency walks a fixed ladder of parameter changes, one
    parameter sector (cosmology, intrinsic alignment, photo-z shifts,
    shear calibrations) per step, and returns to earlier points;
  - TestSettingSequences changes one kind of setting and compares the
    result with a fresh process that saw only the final settings.

Why: a cache that misses a change returns the value of the previous
state, and the likelihood is wrong without an error; a cache that keeps
state makes a result depend on the order of the evaluations. A failure
names the step or the sequence whose vector differs.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s -v ./projects/lsst_y1/tests/data_vector/test_cache_consistency.py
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

# Unit test: sector-wise cache invalidation (the parameter ladder).
#
# CosmoLike caches each expensive stage behind the change marker of its
# parameter sector (cosmology, intrinsic alignment, photo-z shifts, shear
# calibrations). The test walks a fixed ladder of one-sector steps in one
# process, visits a scramble point, and returns to the ladder's end; a
# second instance walks the mirrored ladder. In NLA and TATT it asserts:
# every step changes the vector, M-only steps rescale by the analytic
# (1+m_i)(1+m_j) factors, a no-op update changes nothing, and both returns
# reproduce the recorded vector bit for bit. Cobaya's cache is bypassed.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest -s -v ./projects/lsst_y1/tests/data_vector/test_cache_consistency.py::TestCacheConsistency

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestCacheConsistency = u.cache_ladder_suite(
    u, name="TestCacheConsistency")


# Setting sequences: settings changed in one process vs a fresh process.
#
# Each sequence changes one kind of setting in one process and compares the
# result bit for bit with a process that saw only the final settings (or
# expects the named error). The shared sequences are documented in
# cosmolike_core/shared_test_units/suites.py; the project adds its own below.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest -s -v ./projects/lsst_y1/tests/data_vector/test_cache_consistency.py::TestSettingSequences

# The shared sequences on this project's examples: example 1 computes
# cosmic shear (5 source bins), example 2 has 5 lens bins.
SEQUENCES = u.common_sequences(
    "real",
    shear_example="example1",
    lens_example="example2",
    nsource=5,
    nlens=5,
    tatt=True,
    rebuild_example="example1",
    baryons=("antilles-2", "baryons_logPkR.h5"),
)

TestSettingSequences = u.setting_sequence_suite(
    u,
    name="TestSettingSequences",
    sequences=SEQUENCES,
)


if "__main__" == __name__:
    unittest.main(verbosity=2)
