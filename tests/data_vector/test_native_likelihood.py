"""Check the likelihood's data wiring independently of the compiled code.

A reader bug present at freeze time passes every frozen-reference test, so
these checks rebuild the numbers from the files with numpy:
  1. the mask, data vector and covariance the .dataset file names give
     residual^T C^-1 residual on the retained block, which must equal
     -2 ln L of the compiled likelihood;
  2. the vector get_datavector returns, scored again with compute_logp,
     must reproduce the Cobaya log-likelihood at the same point.
The model is the frozen 3x2pt configuration (example2, NLA).

To run (from the Cocoa/ folder, start_cocoa.sh sourced):

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_native_likelihood.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ.setdefault("OMP_NUM_THREADS", "4")

import sys

import numpy as np
import pytest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.native_likelihood_suite import (
    check_fiducial_likelihood_matches_its_vector,
    check_mask_data_and_quadratic_form,
)

# The frozen configuration under test: example2 is the 3x2pt
# combination (lsst_y1.combo_3x2pt) in its NLA variant.
EXAMPLE = "example2"


@pytest.fixture(scope="module")
def likelihood():
    """Build the frozen 3x2pt model once and evaluate its frozen point.

    scope="module" builds the model once and shares it among the tests
    of this file. The code after yield runs when the last test
    finishes and closes the model.

    Returns (through yield):
      (likelihood instance, Cobaya model, sampled point, the Cobaya
      evaluation result at that point, the full input dictionary of
      the point including fixed and derived inputs).
    """
    u.require_cocoa_environment()
    u.verify_frozen()
    info = u.load_frozen_info(EXAMPLE, tatt=False)
    name = u.EXAMPLES[EXAMPLE]["likelihood"]
    model = u.make_model(info)
    try:
        instance = model.likelihood[name]
        point = u.build_point(
            model,
            EXAMPLE,
            tatt=False,
        )
        result = model.logposterior(point, cached=False)
        # check_sampled orders the point as Cobaya does; to_input adds
        # the fixed and derived input parameters, the full set of
        # keyword arguments Cobaya hands the likelihood
        ordered = model.parameterization.check_sampled(point)
        inputs = dict(model.parameterization.to_input(ordered))
        yield (
            instance,
            model,
            point,
            result,
            inputs,
        )
    finally:
        model.close()



def test_mask_data_and_quadratic_form(likelihood):
    """Rebuild the retained covariance and check the native quadratic form."""
    import cosmolike_lsst_y1_interface as ci
    check_mask_data_and_quadratic_form(likelihood, ci)


def test_fiducial_likelihood_matches_its_vector(likelihood):
    """Rescore the vector returned at the frozen point."""
    check_fiducial_likelihood_matches_its_vector(likelihood, u)
