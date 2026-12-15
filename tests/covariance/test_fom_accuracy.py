"""Numerical and matrix checks shared by the survey covariance runners."""

from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[4] / "external_modules/code/cosmolike_core"
sys.path.insert(0, str(CORE))

from shared_test_units.covariance_checks import (
    test_combined_change_cannot_hide_behind_small_steps,
    test_corrupt_covariance,
    test_default_meets_full_screen,
    test_indefinite_even_with_positive_diagonal,
    test_mask_before_solve_and_marginalize,
    test_no_qualifying_setting,
    test_one_flat_direction_does_not_certify_the_other,
)


def test_survey_profiles_match_the_covariance_run(tmp_path):
    """Check the three survey cases through the production reader without CAMB."""
    from accuracy_profiles import profiles
    from test_command_line import input_info, load_run_configuration, survey, write_input
    from shared_test_units.covariance_profiles import resolve

    settings, _ = load_run_configuration(
        filename=write_input(tmp_path=tmp_path, info=input_info()),
        survey=survey,
    )
    cases = profiles()
    assert tuple(cases) == ("mcmc", "midpoint", "postprocessing")
    expected = {
        "mcmc": (128, 65000, 224, 4097, 10),
        "midpoint": (256, 132500, 312, 8193, 45),
        "postprocessing": (512, 200000, 399, 16385, 120),
    }
    for label, case in cases.items():
        trial = resolve(original=settings, profile=case)
        actual = (
            trial["limber_nquad"],
            trial["ell_max"],
            trial["nonlimber_lmax"],
            trial["nonlimber_nchi"],
            trial["cosmology"]["kmax"],
        )
        assert expected[label] == actual
        assert 96 == trial["halo_mass_nquad"] == trial["angle_nquad"]
        assert trial["cosmology"]["mnu"] == 0
