"""The joint refinement of the non-Limber cap and the integration level (lsst_y1).

When the MCMC non-Limber setting of the 3x2pt example is refined, does the
error come from the cap (with its early exits) or from the integration
level? The study lives in the shared module
external_modules/code/cosmolike_core/shared_test_units/nonlimber_checks.py:
its docstring explains the settings, the rows and the records. This driver
gives the project's inputs: the real-space 3x2pt blocks, the FKEM
projection the example must run, and the three boundary points of the
committed record (rows 51-53). The section "The joint refinement" of
tests/data_vector/README.md has the physics and results.

Outputs in --output-dir (default
projects/lsst_y1/chains/nonlimber_joint_refinement/):
nonlimber_cap_reference.json (read by plot_nonlimber_points.py), .npz
(detail vectors) and .txt (the tables). The level-7 vectors go to the
reference store.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --bind-to none python -m mpi4py \\
        projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --mpi

--dry-run runs the configuration, initialization and A/B/A checks, times
one evaluation of every setting, prints the plan and writes nothing.
"""

import os

# OpenMP and BLAS read these when the compiled libraries load, so they are
# set before numpy, Cobaya or cosmolike is imported. Cobaya's own MPI stays
# off: with --mpi the study splits the points.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

# The tests folder is not a package; put it on the import path so the
# project's harness (tests/cocoa_test_utils.py) imports from any folder.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
sys.path.insert(0, os.path.join(os.path.dirname(TESTS_DIR), "interface"))
import cocoa_test_utils as u

from shared_test_units.nonlimber_checks import JointRefinement, main
from shared_test_units.survey_points_and_blocks import OPTICAL_BLOCKS

# The three boundary points, rows 51-53 of the record: the original
# (replaced) draws of seeds 151, 161 and 165 (slots 15, 25 and 29 of
# tests/nmodels_points_example2.npz, its "original_seeds") with Omega_m
# moved to 0.473, 0.474 and the upper edge of the prior
# (0.47499999999999987 in the baseline yaml); row 53 also sets
# n_s = 1.0399. The same coordinates are rows 51-53 of the committed
# record figures/nonlimber_cap_reference.json.
# The shear calibrations and photo-z shifts below are the fiducial values;
# boundary_points draws them from their Gaussian priors with the seed of
# each point (BOUNDARY_SEEDS), like every point set of the tests.
BOUNDARY_SEEDS = (151, 161, 165)
BOUNDARY_POINTS = (
    {
        "As_1e9": 2.229484606142824,
        "H0": 65.80424509460228,
        "LSST_A1_1": 2.094100487761734,
        "LSST_A1_2": 1.8951071666522772,
        "LSST_B1_1": 1.839239853123123,
        "LSST_B1_2": 1.8539068303076665,
        "LSST_B1_3": 0.8150997600037596,
        "LSST_B1_4": 2.7897676726678036,
        "LSST_B1_5": 1.7542278847905488,
        "LSST_DZ_L1": 0.00457604,
        "LSST_DZ_L2": 0.000309875,
        "LSST_DZ_L3": 0.00855907,
        "LSST_DZ_L4": -0.00316269,
        "LSST_DZ_L5": -0.0146753,
        "LSST_DZ_S1": 0.0414632,
        "LSST_DZ_S2": 0.00147332,
        "LSST_DZ_S3": 0.0237035,
        "LSST_DZ_S4": -0.0773436,
        "LSST_DZ_S5": -8.67127e-05,
        "LSST_M1": 0.0191832,
        "LSST_M2": -0.0431752,
        "LSST_M3": -0.034961,
        "LSST_M4": -0.0158096,
        "LSST_M5": -0.0158096,
        "ns": 0.9647208567846401,
        "omegab": 0.031373231078400614,
        "omegam": 0.473,
    },
    {
        "As_1e9": 3.3207913892836176,
        "H0": 72.17995874227454,
        "LSST_A1_1": -2.544105431230197,
        "LSST_A1_2": -0.567969358252939,
        "LSST_B1_1": 2.4318775317826704,
        "LSST_B1_2": 0.9086502882335697,
        "LSST_B1_3": 2.680841543579887,
        "LSST_B1_4": 1.7720401041372709,
        "LSST_B1_5": 1.7524858618221684,
        "LSST_DZ_L1": 0.00457604,
        "LSST_DZ_L2": 0.000309875,
        "LSST_DZ_L3": 0.00855907,
        "LSST_DZ_L4": -0.00316269,
        "LSST_DZ_L5": -0.0146753,
        "LSST_DZ_S1": 0.0414632,
        "LSST_DZ_S2": 0.00147332,
        "LSST_DZ_S3": 0.0237035,
        "LSST_DZ_S4": -0.0773436,
        "LSST_DZ_S5": -8.67127e-05,
        "LSST_M1": 0.0191832,
        "LSST_M2": -0.0431752,
        "LSST_M3": -0.034961,
        "LSST_M4": -0.0158096,
        "LSST_M5": -0.0158096,
        "ns": 0.9946700007700965,
        "omegab": 0.053809561552588384,
        "omegam": 0.474,
    },
    {
        "As_1e9": 2.156704262006409,
        "H0": 72.32177742675202,
        "LSST_A1_1": 2.708882744576866,
        "LSST_A1_2": 4.42620923314284,
        "LSST_B1_1": 2.68906684209031,
        "LSST_B1_2": 1.060226315596225,
        "LSST_B1_3": 1.0482135612255403,
        "LSST_B1_4": 2.9649191410995623,
        "LSST_B1_5": 2.9944918038845536,
        "LSST_DZ_L1": 0.00457604,
        "LSST_DZ_L2": 0.000309875,
        "LSST_DZ_L3": 0.00855907,
        "LSST_DZ_L4": -0.00316269,
        "LSST_DZ_L5": -0.0146753,
        "LSST_DZ_S1": 0.0414632,
        "LSST_DZ_S2": 0.00147332,
        "LSST_DZ_S3": 0.0237035,
        "LSST_DZ_S4": -0.0773436,
        "LSST_DZ_S5": -8.67127e-05,
        "LSST_M1": 0.0191832,
        "LSST_M2": -0.0431752,
        "LSST_M3": -0.034961,
        "LSST_M4": -0.0158096,
        "LSST_M5": -0.0158096,
        "ns": 1.0399,
        "omegab": 0.05527449669862047,
        "omegam": 0.47499999999999987,
    },
)


def boundary_points(
    info,  # the Cobaya input dictionary of the example
    points,  # the broad points (unused: these boundary points are fixed)
    held,  # their held flags (unused)
):
    """Return the three boundary points with their Gaussian-prior values drawn.

    Each point of BOUNDARY_POINTS keeps its other values; its parameters
    with Gaussian priors (the shear calibrations and the photo-z shifts)
    are drawn from the priors of info with the seed of BOUNDARY_SEEDS
    (shared_test_units.common.draw_gaussian_prior_values).

    Arguments:
      info         = the Cobaya input dictionary of the example.
      points, held = unused; the shared module passes them to every rule.

    Returns:
      a list of three {sampled name: value} dictionaries.
    """
    from shared_test_units.common import draw_gaussian_prior_values

    boundary = []
    for seed, point in zip(BOUNDARY_SEEDS, BOUNDARY_POINTS, strict=True):
        boundary.append(draw_gaussian_prior_values(info=info, point=point, seed=seed))
    return boundary


# The example runs FKEM clustering and galaxy-galaxy lensing below the cap
# (no low-rank engine, no Limber-only switch). The detail rows split the
# gamma_t and w(theta) blocks; cosmic shear does not change between them.
study = JointRefinement(
    project="lsst_y1",
    probe="3x2pt",
    space="real",
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    blocks=OPTICAL_BLOCKS,
    split=("gs", "gg"),
    projection={
        "nonlimber_lowrank_gg": 0,
        "adopt_limber_gg": 0,
        "adopt_limber_gs": 0,
    },
    boundary=boundary_points,
    boundary_text=("BOUNDARY_POINTS of the producer, Gaussian-prior values drawn "
                   "with BOUNDARY_SEEDS"),
)


if "__main__" == __name__:
    sys.exit(main(u=u, study=study, script=__file__))
