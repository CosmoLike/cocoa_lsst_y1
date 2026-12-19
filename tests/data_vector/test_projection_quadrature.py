"""Check that each per-probe radial multiplier acts on its own probe only.

integration_accuracy_xy multiplies the radial nodes of probe xy (ss, gs,
gg) on top of integration_accuracy. On the frozen 3x2pt configuration,
with the spectra fixed, the test checks that raising one multiplier
changes only that probe's block (and both FKEM Limber inputs for gs and
gg), that a reset restores the vector bit for bit, that the yaml and the
setter give the same vector, and that zero, negative or non-finite
multipliers are refused.

To run (from the Cocoa/ folder, start_cocoa.sh sourced):

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_projection_quadrature.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ.setdefault("OMP_NUM_THREADS", "4")

from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.small_suites import (
    invalid_probe_quadrature_factor,
    probe_quadrature_round_trip,
)

import numpy as np
import pytest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
# insert(0, ...) puts the folder first in the search order.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u


# Probe order matches compute_data_vector_3x2pt_real_sizes.
PROBES = ('ss', 'gs', 'gg')
FORWARDED = 'gs'
FKEM_PROBES = ('gs', 'gg')
INTERFACE_DIR = Path(__file__).resolve().parents[2] / "interface"
INTERFACE_MODULE = "cosmolike_lsst_y1_interface"

def test_probe_quadrature_round_trip():
    """Check probe ownership and exact restoration after each setter call."""
    import cosmolike_lsst_y1_interface as ci
    probe_quadrature_round_trip(u, ci, PROBES, FORWARDED, FKEM_PROBES)

@pytest.mark.parametrize(("keyword", "value"), [("integration_accuracy_ss", "0"),
     ("integration_accuracy_gs", "-1"),
     ("integration_accuracy_gg", "nan"),
     ("integration_accuracy_gs", "inf")])
def test_invalid_probe_quadrature_factor(keyword, value):
    """Check that the native setter rejects a nonpositive or nonfinite factor."""
    invalid_probe_quadrature_factor(INTERFACE_DIR, INTERFACE_MODULE, keyword, value)


def test_grid_baselines_follow_a_fresh_setup():
    """Local and global lensing refinements must give the same nested grid."""
    import cosmolike_lsst_y1_interface as ci

    try:
        ci.initial_setup()
        baseline = ci.get_lensing_efficiency_nodes()
        for local_first in (True, False, True):
            ci.initial_setup()
            assert baseline == ci.get_lensing_efficiency_nodes()
            if local_first:
                ci.init_lensing_efficiency_refinement(3)
            ci.init_accuracy_boost(1.5)
            if not local_first:
                ci.init_lensing_efficiency_refinement(3)

            # Doubling the interval count and then tripling it keeps
            # the endpoints. Reapplying the global boost is idempotent.
            expected = 6*(baseline - 1) + 1
            assert expected == ci.get_lensing_efficiency_nodes()
            ci.init_accuracy_boost(1.5)
            assert expected == ci.get_lensing_efficiency_nodes()
    finally:
        ci.initial_setup()


def test_distance_inputs_preserve_the_numpy_owner():
    """Accept lists and slices, and refuse ambiguous or unaligned views."""
    import cosmolike_lsst_y1_interface as ci

    z = np.linspace(0., 2., 9)
    chi = np.linspace(0., 3000., 18)[::2]
    saved = chi.copy()
    shifted = np.frombuffer(bytearray(z.nbytes + 1), dtype=float, offset=1)
    shifted[:] = z
    try:
        ci.initial_setup()
        ci.set_distances(z.tolist(), chi)
        np.testing.assert_array_equal(chi, saved)
        with pytest.raises(ValueError, match="one-dimensional"):
            ci.set_distances(z.reshape(1, -1), chi)
        with pytest.raises(ValueError, match="aligned"):
            ci.set_distances(shifted, chi)
    finally:
        ci.initial_setup()
