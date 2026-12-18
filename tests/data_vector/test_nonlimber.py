"""Check the non-Limber clustering and galaxy-galaxy lensing predictions.

Below a multipole cap (lmax_nonlimber), the clustering spectra C_l^gg
and the galaxy-galaxy lensing spectra C_l^gs are computed without the
Limber approximation, which fails at low l for kernels that overlap in
redshift. The tests, each documented next to its class or function:

  - TestNonLimberGG, TestNonLimberGGL: each Limber flag reaches the C
    code and changes only its own block of the data vector;
  - TestNonLimberLowrankGG: the FKEM and low-rank SVD clustering engines
    agree at the frozen fiducial;
  - TestNonLimberTolerance: the early-exit tolerance, the FKEM hand-off
    and the noise they put into finite-difference derivatives;
  - TestWggScaleCut: the UV-fraction scale cut of w(theta);
  - test_focused_projection_tolerance,
    test_svd_nonlinear_bias_white_noise_window and the test_bias_*
    functions: the quadratic-bias engine study (nonlimber_bias.py);
  - test_scan_*, test_limber_scan_decision, test_selected_settings_report:
    the selection and record rules of the settings scans, on synthetic
    numbers (no model).

A failed class test means that a non-Limber setting does not reach the
C code, changes the wrong block, leaves state behind, or moves the
frozen chi2. A failed rule test means that a selection or record rule
of the scans changed. Each message names the setting or the rule.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_nonlimber.py

Started as a script with --bias-study STAGE, the file runs one stage of
the quadratic-bias engine study instead (nonlimber_bias.py lists the
stages and the MPI command); without --bias-study, unittest runs the
test classes.
"""

import os
import sys

# The bias study with --mpi splits its points over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# sys.argv[1:] is the list of command-line arguments after the script.
if "--bias-study" in sys.argv[1:] and "--mpi" in sys.argv[1:]:
    os.environ["COBAYA_NOMPI"] = "1"

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
import cosmolike_lsst_y1_interface as ci
from pathlib import Path

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# adopt_limber_gg: 0 (the default) computes C_l^gg below the cap with the
# FKEM split (arXiv:1911.11947); 1 uses Limber at every multipole. The
# frozen 3x2pt fiducial (NLA) is evaluated non-Limber, Limber, non-Limber
# in one process, and delta chi2 = delta^T C^-1 delta with
# delta = dv(non-Limber) - dv(Limber) is printed in total and per lens bin.
# Assertions (shared factory, cosmolike_core/shared_test_units/suites.py):
#   1. delta chi2 is above a dead-flag floor (the flag reaches the C code);
#   2. only the clustering entries change, bit for bit elsewhere;
#   3. switching back reproduces the first vector bit for bit;
#   4. delta chi2 matches DCHI2_MEASURED to 5%;
#   5. the default reproduces the frozen reference chi2 (checked last).
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    measured=144.1940215,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The same test as TestNonLimberGG for C_l^gs (adopt_limber_gs), with
# delta chi2 printed per lens-source pair. Limber fails at low l for pairs
# whose kernels overlap in redshift.
# Assertions (shared factory, cosmolike_core/shared_test_units/suites.py):
#   1. delta chi2 is above a dead-flag floor (the flag reaches the C code);
#   2. only the galaxy-galaxy lensing entries change, bit for bit elsewhere;
#   3. switching back reproduces the first vector bit for bit;
#   4. delta chi2 matches DCHI2_MEASURED to 5%;
#   5. the default reproduces the frozen reference chi2 (checked last).
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    measured=1.881711712,
    default=0,
)


# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# nonlimber_lowrank_gg picks the non-Limber clustering engine: 0 = FKEM (the
# default), 1 = the low-rank SVD engine (C_cl_tomo_lowrank in cosmo2D_nonlimber_svd.c,
# built for thin lens bins). The frozen 3x2pt fiducial is evaluated with
# FKEM, SVD, FKEM, and delta chi2 = delta^T C^-1 delta with
# delta = dv(FKEM) - dv(SVD) and each engine's time are printed.
# Assertions (shared factory, cosmolike_core/shared_test_units/suites.py):
#   1. delta chi2 is above a dead-flag floor (the flag reaches the C code);
#   2. only the clustering entries change, bit for bit elsewhere;
#   3. switching back reproduces the first vector bit for bit;
#   4. delta chi2 matches DCHI2_MEASURED to 10%;
#   5. the default reproduces the frozen reference chi2 (checked last).
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# The engine delta chi2 of this project's frozen fiducial, measured
# with both engines at the frozen FKEM cap (225; SVD rank 5) and the
# frozen early-exit tolerances.
DCHI2_MEASURED = 0.0002357332

def _frozen_fkem_cap():
    """Return lmax_nonlimber of the frozen 3x2pt configuration.

    The frozen yaml sets it when it differs from the class default;
    otherwise the class yaml (likelihood/combo_3x2pt.yaml) gives it.

    Returns:
      the FKEM multipole cap, an int.
    """
    from cobaya.yaml import yaml_load_file

    info = yaml_load_file(os.path.join(u.TESTS_DIR, "frozen", "EXAMPLE_EVALUATE2.yaml"))
    # (block,) = ... unpacks a sequence of exactly one entry: it raises
    # ValueError unless the frozen yaml holds exactly one likelihood
    (block,) = info["likelihood"].values()
    if block and "lmax_nonlimber" in block:
        return int(block["lmax_nonlimber"])
    project = os.path.dirname(u.TESTS_DIR)
    defaults = yaml_load_file(os.path.join(project, "likelihood", "combo_3x2pt.yaml"))
    return int(defaults["lmax_nonlimber"])


# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
# Both engines run at the same cap, so the distance measures the engine
# alone: the SVD cap (nonlimber_lowrank_lmax) is set to the FKEM cap
# (lmax_nonlimber) of the frozen 3x2pt configuration.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
    overrides={"nonlimber_lowrank_lmax": _frozen_fkem_cap()},
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The real-space early exit switches a lens bin or a lens-source pair to
# Limber within a tolerance (init_nonlimber_tolerance; 0 = no exit), which
# puts steps into finite-difference derivatives. At the CPL 3x2pt benchmark
# fiducial the suite (shared_test_units/projection_suites.py) compares
# exits-off and core-default tolerances, the stencil noise of w0, wa and
# one bias column (get_stencil_noise, h = 0.025), FKEM caps 150 and 200,
# and FKEM against SVD at the same galaxy-shear cap.
# The CPL benchmark (w0 = -0.9, wa = 0) pins the class tolerances (0.001 gg, 0.0002 gs);
# the bias column of the stencil noise is LSST_B1_5. The controlled comparison
# is recorded in tests/nonlimber_matched_caps_20261119.json.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

import nonlimber_bias
from shared_test_units.nonlimber_checks import build_nonlimber_checks

_checks = build_nonlimber_checks(
    u=u, ci=ci, bias=nonlimber_bias, likelihood="lsst_y1.combo_3x2pt",
)
_ordinary_nonlimber_inputs = _checks["ordinary_inputs"]
_benchmark_nonlimber_settings = _checks["settings"]
_EXPECTED_TOLERANCES, _EXPECTED_LMAX_NONLIMBER = _benchmark_nonlimber_settings()

TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="fisher_reference/3x2pt/benchmark.yaml",
    bias_parameter="LSST_B1_5",
    expected_defaults=_EXPECTED_TOLERANCES,
    expected_lmax_nonlimber=_EXPECTED_LMAX_NONLIMBER,
    evaluate_inputs=_ordinary_nonlimber_inputs,
    interface=ci,
    change_bound=0.1,
    noise_bound=0.002,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.15,
)


# Unit test: the UV-fraction scale cut of w(theta) (cosmo2D_scuts).
#
# The cut of arXiv:2603.13031 splits each C_l^gg at k_max/D(z) (k_max at
# z = 0 in h/Mpc) into IR and UV parts and keeps an angular bin while
# |w_UV|/(|w_UV| + |w_IR|) < 0.05. The shared factory w_gg_scale_cut_suite
# checks, for Limber, FKEM and SVD on the frozen 3x2pt fiducial: the driver
# with the window off against w_gg_tomo, w_IR + w_UV = w, w_IR against an
# exact Limber sum, the UV fraction at k_max = 20 h/Mpc, nested kept bins,
# and an unchanged next evaluation.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestWggScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestWggScaleCut = u.w_gg_scale_cut_suite(
    u,
    name="TestWggScaleCut",
    example="example2",
)


test_focused_projection_tolerance = _checks["focused_projection_tolerance"]
test_svd_nonlinear_bias_white_noise_window = _checks["svd_nonlinear_bias_white_noise_window"]
test_scan_reference_stability = _checks["scan_reference_stability"]
test_scan_postprocessing_fallback = _checks["scan_postprocessing_fallback"]
test_limber_scan_decision = _checks["limber_scan_decision"]
test_selected_settings_report = _checks["selected_settings_report"]
test_bias_compare_caps = _checks["bias_compare_caps"]
test_bias_cap_figures = _checks["bias_cap_figures"]


if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        from nonlimber_bias import main

        main(
            u=u,
            ci=ci,
            argv=sys.argv[1:],
        )
    else:
        unittest.main(verbosity=2)
