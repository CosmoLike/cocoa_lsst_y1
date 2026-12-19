"""Check the matter-power models, baryonic feedback and their numerical accuracy.

The classes and the function of this file, each documented next to it:

  - TestBaryonAccuracyAdvisory (BF0-BF7): default against high accuracy
    for each baryonic-feedback method, advisory;
  - TestBaryonDrift and test_emul2_applies_external_baryon_suppression:
    each feedback method against its frozen data vector, and the way the
    likelihood applies a suppression table supplied by a theory block;
  - TestEE2Modifications (tests 18-19): the Cocoa version of
    EuclidEmulator2 (EE2) against the original code, and its
    repeatability;
  - TestHalofitVsEE2 (NL1, NL2): CAMB's HMCode2020 prescriptions
    against the EE2 gravity-only reference.

Why: the nonlinear matter power enters every prediction, so a change of
a model, or of its numerical accuracy, must show up as a delta chi2. A
failing check names the method or the cosmology and its delta chi2.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_matter_power.py

Started as a script, the file runs one of three modes instead:

    --ee2-benchmark NEW_FOLDER [--dry-run] [--install]
        compare the installed EE2 with the original code on the survey's
        own inputs and time the boost call alone
        (shared_test_units/emulator_inputs_and_ee2.py); --dry-run checks the inputs
        without building EE2, --install publishes the records;
    --redraw-ee2 RESULT_FOLDER
        redraw the EE2 figures from a saved benchmark;
    --redraw TABLE_FOLDER
        redraw the NL1/NL2 comparison from its saved tables, no model.
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys
import unittest
from pathlib import Path

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.small_suites import check_cb_power_option


def test_skip_unused_cb_power_preserves_vector():
    """Omit P_cb only for a 3x2pt model with no halo terms."""
    check_cb_power_option(u=u, example="example2")


# Baryonic feedback accuracy checks BF0-BF7: default vs high accuracy.
#
# Built by baryon_accuracy_suite (cosmolike_core/shared_test_units/suites.py;
# the physics is in the cosmolike_core README, baryonic-feedback section).
# Each check evaluates example1 (cosmic shear, NLA) with one bfmt feedback
# method and reports an advisory delta chi2 between default and high
# accuracy; BF0 scans the accuracy knobs one at a time. Methods and points:
# cocoa_test_utils.BARYON_METHODS and BARYON_POINT_OVERRIDES. Expect minutes
# per check.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonAccuracyAdvisory = u.baryon_accuracy_suite(u)


# Baryonic feedback drift tests and the EMUL2 provider check.
#
# Built by baryon_drift_suite (cosmolike_core/shared_test_units/suites.py).
# Each test evaluates example1 with one bfmt feedback method against that
# method's frozen data vector (generate_frozen_reference.py --baryons) and
# asserts chi2 <= chi2_tolerance. The EMUL2 check injects a theory block to
# test how the likelihood applies the factors and handles an invalid result.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonDrift = u.baryon_drift_suite(u)


def test_emul2_applies_external_baryon_suppression():
    """Check the external ratio on nonlinear power and its cache restoration."""
    import cosmolike_lsst_y1_interface as ci
    from shared_test_units.small_suites import (
        check_external_baryon_suppression,
    )

    project = Path(__file__).resolve().parents[2]
    check_external_baryon_suppression(
        ci,
        yaml_path=project / u.test_yaml("EXAMPLE_EMUL2_EVALUATE1.yaml"),
        likelihood_name="lsst_y1.cosmic_shear",
        make_model=u.make_model,
        stop_at_error=False,
    )


# Unit tests 18-19: the Cocoa modifications of EuclidEmulator2 (EE2_GIT_COMMIT
# of set_installation_options.sh: OpenMP, 1,010 redshifts, get_boost2, leak
# and interpolation fixes).
#  18. the installed EE2 against the original code (commit ff59f66), built
#      side by side from the local clone with a compatibility patch
#      (EE2_ORIGINAL_SHIM): delta^T C^-1 delta of the cosmic-shear NLA vector
#      below CHI2_TOLERANCE at NONLINEAR_COMPARISON_POINTS. It skips when
#      the clone lacks the original commit.
#  19. race check with EE2 on: the fiducial fresh and as the 10th of 10
#      cosmologies must agree within RACE_TOLERANCE.
#
# To run (from the Cocoa/ folder, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py::TestEE2Modifications

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestEE2Modifications = u.ee2_suite(
    u,
    name="TestEE2Modifications",
    race=(
        'test_x19_ee2_race_ten_in_a_row',
        19,
        'example1',
        'example1 (cosmic shear, NLA+EE2)',
    ),
    original=(
        'test_x18_ee2_modifications_vs_original',
        18,
        'example1',
    ),
)


# NL1 compares cosmic shear and NL2 full 3×2pt for ten shared cosmologies.
# Each probe uses the same masked inverse covariance to score two nonlinear
# matter-power prescriptions against the EE2 gravity-only reference:
# CAMB's mead2020, and mead2020_feedback at log10(T_AGN/K) = 7.7.
# EE2 supplies its boost below z=10; higher redshifts use mead2020.
# The feedback distance therefore includes the physical suppression itself.
#
# Paired tables from each mask are saved under chains/nonlinear_comparison/.
# The module's --redraw option reads one pair without evaluating a model.
# The class and method names preserve the existing pytest selectors.
TestHalofitVsEE2 = u.nonlinear_suite(
    u,
    name="TestHalofitVsEE2",
    cases=(
        (
            'test_nl1_halofit_vs_ee2_cosmic_shear',
            'NL1',
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_nl2_halofit_vs_ee2_3x2pt',
            'NL2',
            'example2',
            'example2 (3x2pt',
        ),
    ),
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if "--ee2-benchmark" in sys.argv[1:] or "--redraw-ee2" in sys.argv[1:]:
        from shared_test_units.emulator_inputs_and_ee2 import main

        main(u, sys.argv[1:])
    elif "--redraw" in sys.argv[1:]:
        import argparse
        from shared_test_units.figures import redraw_nonlinear_comparison

        parser = argparse.ArgumentParser(description="Redraw the nonlinear comparison.")
        parser.add_argument(
            "--redraw",
            type=Path,
            required=True,
            metavar="TABLE_DIRECTORY",
        )
        print(redraw_nonlinear_comparison(directory=parser.parse_args().redraw))
    else:
        unittest.main(verbosity=2)
