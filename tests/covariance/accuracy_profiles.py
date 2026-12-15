"""Resolve the LSST Y1 3x2pt profiles and the independent halo refinements.

The MCMC example supplies the fast endpoint. The Table 1 producer supplies
the postprocessing endpoint. Both endpoints use one common covariance
quadrature for all galaxy and shear pairs.
"""

from pathlib import Path
import sys


def _controls(
    native,  # resolved likelihood settings
    camb,  # resolved CAMB extra arguments
):
    """Read the controls shared with the covariance at one endpoint."""
    if (camb["halofit_version"] != "mead2020"
            or camb["nnu"] != 3.046
            or camb["standard_neutrino_neff"] != 3.046
            or camb["lens_potential_accuracy"] != 1):
        raise ValueError("Verify the 3x2pt CAMB model, neutrino and lensing settings")
    return {
        "accuracyboost": native["accuracyboost"],
        "lmax": native["lmax"],
        "lmax_nonlimber": native["lmax_nonlimber"],
        "nonlimber_accuracyboost": native["nonlimber_accuracyboost"],
        "kmax_boltzmann": native["kmax_boltzmann"],
        "AccuracyBoost": camb["AccuracyBoost"],
        "k_per_logint": camb["k_per_logint"],
        "kmax": camb["kmax"],
    }


def profiles():
    """Return three survey profiles and two halo refinements of Postprocessing.

    Use the same Cobaya defaults and selection record as the data-vector
    comparison. Keep both the input and effective CAMB wavenumber range
    in the plan. The covariance never uses the likelihood's early exits.

    Returns:
      The five requested covariance calculations in reporting order.
    Raises:
      ValueError if the endpoints no longer match the calibrated ladder.
    """
    data_vector = Path(__file__).resolve().parents[1] / "data_vector"
    sys.path.insert(0, str(data_vector))
    import score_w0wa_table1_post as table

    probe = "3x2pt"
    info, like = table.accuracy.configuration(probe=probe)
    ladder, _ = table.accuracy.candidates(
        info=info,
        like=like,
        probe=probe,
    )
    post, _ = table.table1_setting(
        probe=probe,
        ladder=ladder,
        output_root=data_vector / "w0wa_accuracy",
    )
    path = data_vector / "w0wa_accuracy" / probe / "table1_postprocessing.txt"
    digest = table.accuracy.canonical(post)
    expected_line = f"# setting sha256 (canonical JSON): {digest}"
    if expected_line not in path.read_text().splitlines():
        raise ValueError(f"{path} does not match the selected postprocessing controls")
    start = _controls(
        native=info["likelihood"][like],
        camb=info["theory"]["camb"]["extra_args"],
    )
    end = _controls(native=post["likelihood"], camb=post["camb"])
    # A changed endpoint needs its numerical ranges and the common
    # Gaussian quadrature reviewed together before the derivative run.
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
    middle = {}
    for key, pair in expected.items():
        values = start[key], end[key]
        if values != pair:
            raise ValueError(f"3x2pt {key} endpoints {values} differ from {pair}")
        middle[key] = (start[key] + end[key]) / 2
    # Round the half-integer multipole upward, then convert the
    # exclusive data-vector limit to the inclusive covariance cutoff.
    middle["lmax_nonlimber"] = (start["lmax_nonlimber"] + end["lmax_nonlimber"] + 1) // 2

    result = {
        "mcmc": start,
        "midpoint": middle,
        "postprocessing": end,
    }
    for level, row in enumerate(result.values(), start=1):
        row["integration_accuracy_limber"] = level
        row["lmax"] = int(row["lmax"])
        row["k_per_logint"] = int(row["k_per_logint"])
        requested = row["kmax_boltzmann"] * row["accuracyboost"]
        row["effective_kmax"] = max(row["kmax"], requested)
        # set_nl_nchi rounds the combined data-vector factor up to a
        # power of two. Retain the covariance's own starting mesh.
        factor = row["accuracyboost"] * row["nonlimber_accuracyboost"]
        radial = 1
        while radial < factor:
            radial *= 2
        row["radial_boost"] = radial
    # Reuse the original Postprocessing matrix as the 96-node halo baseline.
    result["halo_128"] = dict(end, integration_accuracy_halo=1)
    result["halo_256"] = dict(end, integration_accuracy_halo=2)
    return result
