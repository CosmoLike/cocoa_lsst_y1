"""Unit test: the FoM-noise estimate of cosmolike_notebook_utils.fisher.

Pure numpy checks (no CosmoLike, no CAMB) of get_stencil_noise,
get_fom_noise_weights and predict_fom_noise: the hand-worked 3x3 toy
Fisher matrix of the lssty1xdesi fisher_machinery note, a random
positive-definite F (first order against the exact ratio), and a synthetic
data vector with noise of known whitened size. The last five tests cover
shear_calibration_derivatives and sample_matter_emulator_fisher, helpers
of tests/check_fom_convergence.py.

To run (from the Cocoa/ folder, cocoa environment active):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_fisher_noise.py
"""

from shared_test_units.fisher_noise_suite import (
    test_bounded_fisher_gaussian_keeps_coupled_amplitude_cut,
    test_bounded_fisher_gaussian_proposal_matches_truncated_normal,
    test_bounded_fisher_keeps_uniform_null_direction,
    test_derivative_equals_get_ddv,
    test_exact_shear_calibration_matches_five_point,
    test_exact_shear_calibration_refuses_other_active_probes,
    test_first_order_agrees_with_exact_ratio_at_small_a,
    test_input_validation,
    test_mean_spurious_prior,
    test_noise_estimate_recovers_sigma0,
    test_smooth_vector_gives_eps4_noise,
    test_toy_example_of_the_note,
)
