"""Command line options for these tests (bound from cosmolike_core).

pytest requires a conftest.py inside each project's tests folder (it
discovers the file by walking up from the collected tests), so this
file cannot move; its content is the shared implementation in
cosmolike_core/shared_test_units/, bound here. This project's --mask
choices come from its FASTPT_MASK_DATASETS table: the frozen M1
mask, the M2-M6 variants, and the all-ones mask.
"""

import os
import sys

import pytest

# The tests folder first (cocoa_test_utils), then cosmolike_core
# (shared_test_units), both computed from this file's location so the
# imports work no matter where pytest was launched from.
# cocoa_test_utils.py is the project's short binding to the shared
# harness cosmolike_core/shared_test_units/ (it adds the core path
# itself); the explicit core path below only keeps this file
# independent of that import order.
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _TESTS_DIR)
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(
            _TESTS_DIR,
            "..",
            "..",
            "..",
            "external_modules",
            "code",
            "cosmolike_core",
        ),
    ),
)
import cocoa_test_utils as u
import shared_test_units as _cct


def pytest_addoption(parser):
    """Register --high and --mask on pytest's parser.

    The shared implementation and its documentation live in
    shared_test_units.conftest_addoption. tuple(...) of the mask table
    hands over its keys in insertion order, "frozen" first.

    Arguments:
      parser = pytest's option parser (supplied by pytest).

    Returns:
      nothing; the options become readable through config.getoption.
    """
    _cct.conftest_addoption(parser, tuple(u.FASTPT_MASK_DATASETS))
    parser.addoption("--mpi-classes", action="store_true",
                     help="Distribute isolated fiducial checks and whole shared fixtures over MPI ranks")
    parser.addoption("--mpi-fastpt", action="store_true",
                     help="Distribute FAST-PT probes and alignment points")
    parser.addoption("--mpi-nmodels", action="store_true",
                     help="Distribute the points of each N-models check over MPI ranks")


def pytest_configure(config):
    """Copy the option values where the test classes read them.

    The shared implementation and its documentation live in
    shared_test_units.conftest_configure.

    Arguments:
      config = pytest's configuration object (supplied by pytest).

    Returns:
      nothing; the environment of this process gains the variables
      COCOA_FASTPT_HIGH and COCOA_FASTPT_MASK, which the FAST-PT
      checks in test_fastpt.py and the nonlinear checks in
      test_matter_power.py read.
    """
    _cct.conftest_configure(config)
    modes = ("--mpi-classes", "--mpi-fastpt", "--mpi-nmodels")
    if 1 < sum(config.getoption(mode) for mode in modes):
        raise pytest.UsageError("Choose one MPI work distribution.")
    if config.getoption("--mpi-nmodels") or config.getoption("--mpi-fastpt"):
        from mpi4py import MPI

        if config.getoption("--mpi-nmodels"):
            u.NMODELS_COMM = MPI.COMM_WORLD
        else:
            u.FASTPT_COMM = MPI.COMM_WORLD


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Assign whole fixtures after pytest has applied the user's -k selection."""
    if config.getoption("--mpi-fastpt"):
        # The two single-point reference checks need just one process.
        if 0 != u.FASTPT_COMM.Get_rank():
            items[:] = [item for item in items if item.parent.name != "TestFastptTatt"]
    if config.getoption("--mpi-classes"):
        from mpi4py import MPI
        from shared_test_units.worker_process import distribute_classes

        distribute_classes(config=config, items=items, comm=MPI.COMM_WORLD)
