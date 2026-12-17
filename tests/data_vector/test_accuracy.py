"""Fiducial numerical-accuracy checks A0–A6, 50-point check AX99, native quadrature.

Each check scores two predictions of the same point with
delta chi2 = (v_pushed - v_ordinary)^T P (v_pushed - v_ordinary), where
P is the inverse covariance of the masked data vector. The fiducial
checks evaluate the one frozen point, each setting in its own worker
process: A0 raises one entry of ACCURACY_KNOBS at a time, and A1-A6
evaluate shear, 2x2pt and 3x2pt with NLA and TATT. AX99 is the
N-random-models check: it evaluates the MCMC setting at the stress
points of tests/nmodels_points_example2.npz (and the focused points)
against the stored pushed vectors of tests/frozen/.

The native integration checks compare quadrature settings with level 7
at the focused points (MCMC setting) and the broad points
(postprocessing setting). References come from the reference store
when their key matches (--recompute-references computes them again).
Rules and results: tests/data_vector/README.md.

The A checks, AX99 and the native scan are advisory: they print delta
chi2 and do not fail on its size. test_focused_native_accuracy
fails when the MCMC quadrature differs from level 7 by delta chi2 of
0.2 or more at a focused point. Any check fails when a point table or a
stored reference no longer matches its pin. The message names the point
and the setting.

Run the tests from the Cocoa/ folder (start_cocoa.sh sourced). The file
is far slower than the rest of the suite; the native integration scan
takes hours, so pytest skips it unless COCOA_TEST_NATIVE_SCAN=1:

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_accuracy.py

To run the rest of the suite without this file:

    python -m pytest ./projects/lsst_y1/tests --ignore \\
        ./projects/lsst_y1/tests/data_vector/test_accuracy.py

The cost search (timing thread count, single-threaded BLAS):

    OMP_NUM_THREADS=5 COCOA_NATIVE_COST_SEARCH=1 \\
        python -m pytest -s \\
        projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_cost_search

Started as a script, the first argument selects one mode (the end-to-end
scripts run_numerical_accuracy.sh and check_end_to_end.sh run them in
order); probe P is shear or 3x2pt:

    python projects/lsst_y1/tests/data_vector/test_accuracy.py MODE ...

    --native-mpi --native-output NEW_FOLDER [--recompute-references]
        the native integration scan on MPI ranks (TestNativeIntegrationAccuracy);
    --install-native SCAN_FOLDER [--figures FOLDER]
        copy a scan's records into tests/data_vector/figures and print
        whether the postprocessing setting changed;
    --redraw-native TABLE_FOLDER
        redraw the native figure from saved tables, without a model;
    --select-focused-native --probe P --output NEW_FOLDER [--mpi]
        select the MCMC native setting of P on its 25 focused points
        (--mpi splits the points over MPI ranks);
    --apply-focused-native NEW_FOLDER --probe P [--change-log FILE] \\
        [--write-yamls]
        report that selection, or write it into the yamls;
    --check-reference-store [--dry-run]
        recompute one stored reference row and compare it with the store;
    diagnose [--mpi] [--cost-point largest | --seed N] ...
        the cost diagnostic (shared_test_units/accuracy_diagnostic.py);
        --cost-point largest picks the broad point with the largest MCMC
        delta chi2 of the N-random-models record.

A mode on MPI ranks starts with mpirun (README.md of this folder gives
the Linux binding options):

    mpirun -n 2 python -m mpi4py \\
        projects/lsst_y1/tests/data_vector/test_accuracy.py \\
        --native-mpi --native-output NEW_FOLDER
"""

import os
import sys

# The MPI modes split their work over MPI ranks with mpi4py.
# COBAYA_NOMPI=1 makes Cobaya behave as if it ran in one process: each
# rank builds and evaluates its own model, and Cobaya's own MPI handling
# (meant for its samplers) never runs. Cobaya reads the variable when it
# is imported, so it is set here, before any import that loads Cobaya.
# COCOA_NATIVE_MPI=1 tells the shared native suite
# (shared_test_units/native_integration.py) to use MPI.COMM_WORLD.
if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
# sys.argv[1:2] is a list holding the first argument, or an empty list
# when there is none (a slice never raises IndexError). The two modes may
# run on MPI ranks (with --mpi); on one process the variable is harmless.
if sys.argv[1:2] in (["diagnose"], ["--select-focused-native"]):
    os.environ["COBAYA_NOMPI"] = "1"
# A mode without MPI support, started by mpirun on R ranks, would run R
# identical copies that write the same files; stop such a launch. An MPI
# launcher puts the number of ranks into the environment before Python
# starts, so no mpi4py import is needed to read it: OMPI_COMM_WORLD_SIZE
# (Open MPI), PMI_SIZE (MPICH and Intel MPI), PMIX_SIZE (PMIx launchers,
# such as Slurm's srun) and MV2_COMM_WORLD_SIZE (MVAPICH2). The check runs
# only when the file is started as a script; pytest imports it.
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        parallel = sys.argv[1:2] in (["diagnose"], ["--select-focused-native"])
        if not native_mpi and not (parallel and "--mpi" in sys.argv):
            raise SystemExit(
                "MPI launch requires --native-mpi, diagnose --mpi or "
                "--select-focused-native --mpi."
            )

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units import native_accuracy
from shared_test_units.survey_settings import PINNED_EXCLUDED
# cocoa_test_utils put the core folder on the import path, so the
# shared package (largest_amplitude_ratio) resolves here
from shared_test_units import projection_suites
import numpy as np
import pytest

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)

TestAccuracyBoundaries = native_accuracy.boundary_suite(script=__file__)
NATIVE_FAMILIES = native_accuracy.NATIVE_FAMILIES
NATIVE_REFERENCE = projection_suites.NATIVE_EXTENDED_REFERENCE
NATIVE_FINER = projection_suites.NATIVE_EXTENDED_FINER

FOCUSED_NATIVE_DEFAULTS = {
    "shear": ("lsst_y1.cosmic_shear",),
    "3x2pt": ("lsst_y1.combo_3x2pt", "lsst_y1.combo_2x2pt"),
}


study = native_accuracy.NativeAccuracy(
    u=u,
    script=__file__,
    defaults=FOCUSED_NATIVE_DEFAULTS,
    reference=NATIVE_REFERENCE,
    finer=NATIVE_FINER,
    excluded=PINNED_EXCLUDED,
)
_native_points = study._native_points
_open_reference_store = study._open_reference_store
plot_native_integration = study.plot_native_integration
NATIVE_PUBLISHED = study.published
_native_selected_setting = study._native_selected_setting
install_native = study.install_native
check_reference_store = study.check_reference_store
select_focused_native = study.select_focused_native
apply_focused_native = study.apply_focused_native
test_focused_native_accuracy = study.test_focused_native_accuracy
test_native_cost_search = study.test_native_cost_search
test_native_cost_ranking = native_accuracy.test_native_cost_ranking
COST_POINT_RULES = native_accuracy.COST_POINT_RULES
cost_point_seed = study.cost_point_seed
_native_focused_table = study._native_focused_table

TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="LSST Y1",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=NATIVE_REFERENCE,
    finer_setting=NATIVE_FINER,
    reuse_camb=True,
    # the finer reference of each family comes from the reference store
    reference_producer=os.path.abspath(__file__),
)


if __name__ == "__main__":
    study.main(native_suite=TestNativeIntegrationAccuracy)
