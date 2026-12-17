"""Resolve the LSST Y1 3x2pt profiles and independent halo refinements.

The MCMC example supplies the fast endpoint. The Table 1 producer supplies
the postprocessing endpoint. Both use one common covariance quadrature
for all galaxy and shear pairs.
"""

from pathlib import Path
import sys

from shared_test_units import covariance_fom_and_checks as common
from shared_test_units.w0wa_scoring import table1_setting


# The direct check_accuracy.py command needs the project namespace on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from projects.lsst_y1.tests.data_vector.test_w0wa_accuracy import accuracy_driver as accuracy


def profiles():
    """Return the three measured profiles and two halo refinements.

    Cobaya resolves the baseline YAML. The selected Table 1 setting is
    verified against the scored record. The covariance retains the input
    and effective CAMB wavenumber range and never uses likelihood early exits.

    Returns:
      The five requested covariance calculations in reporting order.

    Raises:
      ValueError if the Table 1 digest or pinned numerical endpoints change.
    """
    data_vector = Path(__file__).resolve().parents[1] / "data_vector"
    probe = "3x2pt"
    info, like, post, _, digest = common.table1_selection(
        accuracy=accuracy,
        table1_setting=table1_setting,
        output_root=data_vector / "w0wa_accuracy",
        probe=probe,
    )
    path = data_vector / "w0wa_accuracy" / probe / "table1_postprocessing.txt"
    expected_line = f"# setting sha256 (canonical JSON): {digest}"
    if expected_line not in path.read_text().splitlines():
        raise ValueError(f"{path} does not match the selected postprocessing controls")
    start = common.table1_controls(
        native=info["likelihood"][like],
        camb=info["theory"]["camb"]["extra_args"],
    )
    end = common.table1_controls(
        native=post["likelihood"],
        camb=post["camb"],
    )
    expected = {
        "accuracyboost": (1, 3),
        "lmax": (65000, 200000),
        "lmax_nonlimber": (225, 400),
        "nonlimber_accuracyboost": (1, 1),
        "kmax_boltzmann": (5, 40),
        "AccuracyBoost": (1.05, 2),
        "k_per_logint": (10, 50),
        "kmax": (10, 50),
    }
    middle_nonlimber = (start["lmax_nonlimber"] + end["lmax_nonlimber"] + 1) // 2
    return common.table1_profiles(
        start=start,
        end=end,
        expected=expected,
        midpoint_nonlimber=middle_nonlimber,
        detailed_error=True,
    )
