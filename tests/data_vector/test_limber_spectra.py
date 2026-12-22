"""Check the source redshift limits in the LSST Y1 data-vector run."""

import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")


def test_limber_spectra_against_data_vector(tmp_path):
    """Use the covariance integrator as an independent projection check."""
    # Delay imports until this test runs. Cobaya must find Cocoa's CAMB
    # even if this is the first calculation on its MPI rank.
    project = Path(__file__).resolve().parents[2]
    code = project.parents[1] / "external_modules/code"
    library = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
    original = sys.path.copy()
    try:
        sys.path[:0] = [
            str(code / "CAMB"),
            str(code / "cosmolike_core"),
            str(library),
            str(project / "tests/covariance"),
        ]
        import pytest
        # Record the MPI rank CPU mask before loading the OpenMP runtime.
        from shared_test_units.covariance_suites import preserve_omp_threads
        import cosmolike_lsst_y1_interface as ci

        if Path(ci.__file__).resolve().parent != library.resolve():
            raise ImportError(f"Expected the interface in {library}, loaded {ci.__file__}")
        if not getattr(ci, "has_covariance", False):
            pytest.skip("The independent projection requires covariance support")

        import survey_inputs
        from shared_test_units.covariance_suites.survey_and_cli import build_gaussian_limber

        *_, compare = build_gaussian_limber(ci=ci, setup=survey_inputs)
        with preserve_omp_threads(ci):
            compare(tmp_path=tmp_path, native_threads=ci)
    finally:
        sys.path[:] = original
