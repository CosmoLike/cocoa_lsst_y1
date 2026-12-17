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
# default), 1 = the low-rank SVD engine (C_cl_tomo_lowrank in cosmo2D.c,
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

def _ordinary_nonlimber_inputs(
    example,  # path of the CPL benchmark relative to the project's tests folder
    tatt,  # this comparison uses nonlinear alignment
):
    """Read the CPL 3x2pt fiducial at ordinary likelihood and CAMB settings.

    The shared tolerance suite calls this function for the configuration
    and the point it evaluates.

    Arguments:
      example = path of the CPL benchmark yaml, relative to the project's
                tests folder.
      tatt    = True asks for TATT intrinsic alignment; this comparison
                runs with NLA only, so True fails the assertion below.

    Returns:
      (info, point): the Cobaya input dictionary without its sampler
      block, and the {parameter: value} point of its evaluate override.
    """
    from cobaya.yaml import yaml_load_file

    assert not tatt
    # the run's copy in a run of run_end_to_end.sh (its selections write
    # the benchmark there), else the committed benchmark
    path = u.test_input(example)
    info = yaml_load_file(str(path))
    point = info.pop("sampler")["evaluate"]["override"]
    return info, point


def _benchmark_nonlimber_settings():
    """Return the non-Limber settings the 3x2pt benchmark runs with.

    The focused non-Limber selection of a test run writes the chosen
    tolerances into the run's copy of this benchmark (u.test_input), so the
    expected values are read here, not written as literals: a new default
    needs no edit of this file.

    Returns:
      ((gg tolerance, gs tolerance), lmax_nonlimber) of the benchmark's
      likelihood block.
    """
    from cobaya.yaml import yaml_load_file

    path = u.test_input("fisher_reference/3x2pt/benchmark.yaml")
    block = yaml_load_file(str(path))["likelihood"]["lsst_y1.combo_3x2pt"]
    tolerances = (block["nonlimber_tolerance_gg"], block["nonlimber_tolerance_gs"])
    return tolerances, block["lmax_nonlimber"]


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


def test_focused_projection_tolerance():
    """A broad disagreement is advisory and a focused value at the limit fails."""
    import numpy as np
    import pytest
    from nonlimber_bias import check_focused_agreement

    groups = np.repeat(["prior", "focused"], 25)
    distances = np.zeros(len(groups))
    distances[0] = 1.
    check_focused_agreement(
        distances=distances,
        groups=groups,
        limit=.2,
    )
    distances[-1] = .2
    with pytest.raises(ValueError, match="strictly below"):
        check_focused_agreement(
            distances=distances,
            groups=groups,
            limit=.2,
        )


def test_svd_nonlinear_bias_white_noise_window():
    """Split the SVD white-noise term at high k and recover ordinary clustering.

    With nonzero quadratic bias, k_cut = 4 h/Mpc and a multipole cap of
    250, this projection samples spherical Bessel functions far above the
    turning point in their argument. Check both the spectrum near the cap
    and the angular correlation that sums all retained multipoles.
    """
    import numpy as np
    from nonlimber_bias import configuration, model_at_center, prediction
    from shared_test_units.projection_suites import W_GG_SCALE_CUT_PARTITION_RTOL

    (
        info,
        center,
        _,
    ) = configuration(u, mode="svd16")
    (
        model,
        ordinary,
        _,
    ) = model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    with model:
        # Orders below 249 enter the Bessel table; 249–251 straddle the splice.
        ells = np.array([
            100.,
            248.,
            249.,
            250.,
            251.,
        ])
        for observable in ("spectrum", "angular correlation"):
            pieces = []
            for cut, keep_ir in (
                (-1., 1),
                (4., 1),
                (4., 0),
            ):
                if observable == "spectrum":
                    part, _ = ci.C_gg_kwindow_tomo_ells(
                        kmax=cut,
                        keep_ir=keep_ir,
                        ells=ells,
                    )
                else:
                    part = ci.w_gg_kwindow_tomo(kmax=cut, keep_ir=keep_ir)
                assert np.isfinite(part).all(), observable
                pieces.append(part)
            (
                full,
                infrared,
                ultraviolet,
            ) = pieces
            scale = np.abs(infrared) + np.abs(ultraviolet)
            residual = np.abs(infrared + ultraviolet - full)
            assert np.all(residual <= W_GG_SCALE_CUT_PARTITION_RTOL * scale), observable
        np.testing.assert_array_equal(
            ordinary,
            prediction(
                model=model,
                ci=ci,
                point=center,
            ),
        )



def _settings_scan():
    """Import nonlimber_settings_scan and undo its environment settings.

    The module sets OpenMP, BLAS and Cobaya variables when it loads (it
    is a run script); the environment is saved before the import and
    written back after it, so the other tests of this process keep their
    environment.

    Returns:
      the imported module nonlimber_settings_scan.
    """
    saved = dict(os.environ)
    try:
        import nonlimber_settings_scan
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return nonlimber_settings_scan


def test_scan_reference_stability():
    """Cap 800 is the reference; the cap-600 row is reported without a verdict."""
    import numpy as np

    scan = _settings_scan()
    assert 800 == scan.REFERENCE_CAP and 600 == scan.STABILITY_CAP
    settings, reference_index = scan.build_settings(space="real")
    assert {"cap": 800, "gg_tol": 0.0, "gs_tol": 0.0} == settings[reference_index]
    # the two reference caps come last in the cheapest-first order
    order = scan.selection_order(settings=settings)
    caps = [settings[index]["cap"] for index in order[-2:]]
    assert [600, 800] == caps
    stability = settings.index({"cap": 600, "gg_tol": 0.0, "gs_tol": 0.0})
    held = np.array([False, True, False])
    deltas = np.zeros((3, len(settings)))
    deltas[:, stability] = [0.001, 0.5, 0.005]
    lines = scan.reference_stability(settings=settings, deltas=deltas, held=held)
    # the largest value, the median and every point, with no verdict
    assert 2 == len(lines)
    assert "maximum delta chi2 0.5 over the 3 points, median 0.005" in lines[0]
    assert lines[1].endswith("0.001 0.5h 0.005")
    for word in ("passed", "FAILED", "limit"):
        assert word not in " ".join(lines)


def test_scan_postprocessing_fallback():
    """None passes: broad takes the smallest largest, focused the smallest median."""
    import numpy as np

    scan = _settings_scan()
    settings, _ = scan.build_settings(space="real")
    # the loosest example: every row is eligible on the broad sample too
    example = {"cap": min(setting["cap"] for setting in settings),
               "gg_tol": max(setting["gg_tol"] for setting in settings),
               "gs_tol": max(setting["gs_tol"] for setting in settings)}
    order = scan.selection_order(settings=settings)
    held = np.array([False, False, True])
    deltas = np.ones((3, len(settings)))
    # the first row of the order has the smallest median but the largest
    # value 5; the second and third share the largest value 0.3 and the
    # third has the smaller median
    deltas[:, order[0]] = [5.0, 0.01, 0.01]
    deltas[:, order[1]] = [0.3, 0.3, 0.3]
    deltas[:, order[2]] = [0.3, 0.25, 0.25]
    broad = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                example=example, bank="broad")
    assert order[2] == broad["chosen"]
    assert "smallest largest delta chi2" in broad["warning"][0]
    # the MCMC rule on the focused sample stays the smallest median
    focused = scan.choose_setting(settings=settings, deltas=deltas, held=held,
                                  example=example, bank="focused")
    assert order[0] == focused["chosen"]
    assert "smallest median delta chi2" in focused["warning"][0]


def _limber_scan():
    """Import nonlimber_limber_scan and undo its environment settings.

    The module (and the settings scan it imports) sets OpenMP, BLAS and
    Cobaya variables when it loads; the environment is saved before the
    import and written back after it, as in _settings_scan.

    Returns:
      the imported module nonlimber_limber_scan.
    """
    saved = dict(os.environ)
    try:
        import nonlimber_limber_scan
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return nonlimber_limber_scan


def test_limber_scan_decision(tmp_path):
    """One point at or above 0.2 keeps the non-Limber calculation; post bounds by MCMC.

    Arguments:
      tmp_path = a new empty folder for this test. pytest passes it
                 because the argument has this name (a pytest fixture).
    """
    import numpy as np

    limber = _limber_scan()
    # lensing: every point below 0.2, the largest just below; clustering:
    # one point exactly at 0.2 (at or above the limit fails)
    deltas = {
        "adopt_limber_gs": np.array([0.01, 0.199999, 0.05]),
        "adopt_limber_gg": np.array([0.0, 0.2, 0.0]),
    }
    focused = limber.decide(deltas=deltas, bank="focused")
    assert {"adopt_limber_gs": 1, "adopt_limber_gg": 0} == focused
    # broad: the same scores with Limber allowed for both in MCMC give the
    # same answer; an MCMC value 0 keeps 0 even when every point passes
    broad = limber.decide(
        deltas=deltas,
        bank="broad",
        mcmc={"adopt_limber_gs": 1, "adopt_limber_gg": 1},
    )
    assert focused == broad
    passing = {
        "adopt_limber_gs": np.array([0.01, 0.02]),
        "adopt_limber_gg": np.array([0.01, 0.02]),
    }
    bounded = limber.decide(
        deltas=passing,
        bank="broad",
        mcmc={"adopt_limber_gs": 0, "adopt_limber_gg": 1},
    )
    assert {"adopt_limber_gs": 0, "adopt_limber_gg": 1} == bounded
    # refusals: no MCMC value on the broad sample, an unknown sample, a
    # non-finite score
    for bad in (
        {"deltas": passing, "bank": "broad", "mcmc": None},
        {"deltas": passing, "bank": "held", "mcmc": None},
        {"deltas": {"adopt_limber_gs": np.array([np.nan]),
                    "adopt_limber_gg": np.array([0.0])},
         "bank": "focused", "mcmc": None},
    ):
        try:
            limber.decide(**bad)
        except ValueError:
            continue
        raise AssertionError(f"decide accepted {bad}")
    # the record line round trip, read back as the broad run and the
    # installer read it
    text = limber.format_selection(focused)
    assert "adopt_limber_gs 1, adopt_limber_gg 0" == text
    record = tmp_path / limber.RECORD_NAMES["focused"]
    record.write_text("# a header\n" + limber.SELECTION_PREFIXES["focused"] + text + "\n")
    bound, source = limber.mcmc_bound(output_dir=str(tmp_path))
    assert focused == bound and "MCMC decision" in source
    record.unlink()
    bound, source = limber.mcmc_bound(output_dir=str(tmp_path))
    assert {"adopt_limber_gs": 0, "adopt_limber_gg": 0} == bound
    assert "absent" in source and "default" in source


def test_selected_settings_report(tmp_path):
    """Report mode writes no yaml; --from-report applies it or refuses an edited file.

    Arguments:
      tmp_path = a new empty folder for this test (pytest fixture).
    """
    from apply_selected_settings import apply_report, apply_settings

    block = ("likelihood", "lsst_y1.combo_3x2pt")
    camb = ("theory", "camb", "extra_args")
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    for path in (first, second):
        path.write_text("theory:\n  camb:\n    extra_args:\n      kmax: 10.0\n"
                        "likelihood:\n  lsst_y1.combo_3x2pt:\n"
                        "    lmax_nonlimber: 225  # the cap\n")
    original = first.read_text()
    report = tmp_path / "recommended_settings.tsv"
    for path in (first, second):
        changes = apply_settings(path, block, {"lmax_nonlimber": 300}, "unit test",
                                 report, False)
        assert [("lmax_nonlimber", "225", "300")] == changes
    # a CAMB row, as the w0wa selection reports it
    changes = apply_settings(first, camb, {"kmax": 20.0}, "unit test", report, False)
    assert [("kmax", "10.0", "20.0")] == changes
    assert original == first.read_text()
    assert original == second.read_text()
    lines = report.read_text().splitlines()
    assert "file\tblock\tkey\tcurrent\trecommended\tselection" == lines[0]
    assert 4 == len(lines)
    # an edit after the run: that file is refused and left as edited,
    # the other file is written (both blocks)
    edited = original.replace("225", "250")
    second.write_text(edited)
    made, refused = apply_report(report=report, change_log=tmp_path / "log.tsv")
    assert [str(second)] == refused
    assert edited == second.read_text()
    assert 2 == len(made)
    assert "lmax_nonlimber: 300  # the cap" in first.read_text()
    assert "kmax: 20.0" in first.read_text()
    # applying again: the yaml already holds every recommendation of
    # first, which is not a refusal; second is still refused
    made, refused = apply_report(report=report)
    assert [] == made
    assert [str(second)] == refused


def test_bias_compare_caps():
    """The study compares FKEM and SVD at the MCMC cap and at the scan caps 600 and 800."""
    import numpy as np
    import nonlimber_bias
    from shared_test_units.nonlimber_bias import projection_distances

    scan = _settings_scan()
    assert (scan.STABILITY_CAP, scan.REFERENCE_CAP) == nonlimber_bias.SCAN_REFERENCE_CAPS
    caps = nonlimber_bias.compare_caps()
    assert caps == nonlimber_bias.study.compare_caps
    assert nonlimber_bias.STUDY_CAP == nonlimber_bias.study.cap
    assert nonlimber_bias.STUDY_CAP not in caps
    assert caps[-2:] == (600, 800) and len(set(caps)) == len(caps)
    if nonlimber_bias.selected_cap() not in (250, 600, 800):
        assert nonlimber_bias.selected_cap() == caps[0]
    # synthetic layout: shear, galaxy-shear and clustering blocks of two
    sizes = (2, 2, 2)
    base = np.ones((50, 6))
    full = {}
    for suffix, gs in (("", 0.0), ("_cap600", 0.1), ("_cap800", 0.2)):
        for mode, gg in (("fkem", 0.0), ("svd5", 0.01), ("svd16", 0.01)):
            vector = base.copy()
            vector[:, 2:4] += gs
            vector[:, 4:] += gg
            full[mode + suffix] = vector
    pairs, scores, records = projection_distances(
        full=full,
        sizes=sizes,
        precision=np.eye(6),
        compare_caps=(600, 800),
    )
    assert 15 == len(pairs) == len(scores)
    np.testing.assert_allclose(records["fkem_cap800_svd16_cap800"]["focused_max"], 2e-4)
    np.testing.assert_allclose(records["fkem_fkem_cap600"]["focused_max"], 0.02)


def test_bias_cap_figures(tmp_path):
    """Install publishes the per-cap figures; seeding never copies them.

    Arguments:
      tmp_path = a new empty folder for this test (pytest fixture).
    """
    from shared_test_units.nonlimber_bias import STUDY_INSTALLED, install_study, seed_study

    published = tmp_path / "published"
    run = tmp_path / "run"
    published.mkdir()
    run.mkdir()
    for name in ("fisher.npz", "bias_comparison_cap999.png"):
        (published / name).write_text(name)
    for name in (*STUDY_INSTALLED, "bias_comparison_cap600.png",
                 "bias_comparison_cap600.pdf"):
        (run / name).write_text(name)
    install_study(output=run, published=published)
    assert (published / "bias_comparison_cap600.pdf").is_file()
    assert not (published / "bias_comparison_cap999.png").exists()
    seed_study(output=tmp_path / "seeded", published=published)
    seeded = sorted(path.name for path in (tmp_path / "seeded").iterdir())
    assert ["fisher.npz"] == seeded


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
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
