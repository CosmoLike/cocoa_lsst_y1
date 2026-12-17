"""Bind the quadratic-bias engine study to LSST Y1 (a module, not a test file).

Below the multipole cap lmax_nonlimber, the galaxy clustering spectra
C_l^gg have two non-Limber engines: FKEM (the default) and the low-rank
SVD engine (nonlimber_lowrank_gg = 1). The study checks that the two
agree when the quadratic biases b_2 of the five lens bins vary freely.
It evaluates 25 broad points, drawn from the prior, and 25 focused
points, drawn from a local Fisher matrix, and scores each engine pair
with delta chi2 = delta^T C^-1 delta.

The machinery is shared by every project
(cosmolike_core/shared_test_units/nonlimber_bias.py, class BiasStudy);
this file supplies the LSST Y1 inputs and the angular-window stage.

pytest does not collect this file: its name does not start with test_.
test_nonlimber.py imports it, for its unit tests and to run one stage
of the study when started with --bias-study. From the Cocoa/ folder
(start_cocoa.sh sourced), each stage writes into the same new folder:

    python projects/lsst_y1/tests/data_vector/test_nonlimber.py \\
        --bias-study STAGE --output NEW_FOLDER

The stages, in order: preflight, steps, fisher, points, contours,
windows, compare, radial, then redraw-comparison --install to publish.
points --seed-published first copies the published Fisher inputs and
contours into the new folder, so preflight, steps, fisher and contours
can be left out. The stages that evaluate many points take --mpi and
split the points over MPI ranks:

    mpirun -n 2 python -m mpi4py \\
        projects/lsst_y1/tests/data_vector/test_nonlimber.py \\
        --bias-study compare --output NEW_FOLDER --mpi

The compare stage fails when a compared pair (two engines, two SVD
ranks, or one engine at two caps) has a focused delta chi2 of
u.CHI2_TOLERANCE (0.2) or more; the message names the pair. It means
one of the two projections is not accurate enough for this survey at
the focused points. Broad-point distances are reported, never failed.
"""
from pathlib import Path

from cobaya.yaml import yaml_load_file

from shared_test_units.baseline_yamls import test_output, yaml_path
from shared_test_units.nonlimber_bias import (
    BiasStudy,
    check_focused_agreement,
    plot_windows,
)


# The study cap: both engines compute C_l^gg non-Limber up to this
# multipole (lmax_nonlimber = nonlimber_lowrank_lmax). The Fisher matrix
# of the point draw and the first FKEM-SVD comparison use it (its
# published Fisher inputs fix it).
STUDY_CAP = 250
# The reference caps of the non-Limber settings scan
# (nonlimber_settings_scan.py): STABILITY_CAP and REFERENCE_CAP. The
# engines are also compared there, with the quadratic biases free.
SCAN_REFERENCE_CAPS = (600, 800)


def selected_cap():
    """Return the MCMC cap of the example the study starts from.

    The cap is the lmax_nonlimber of the baseline copy of
    EXAMPLE_EVALUATE2.yaml the tests read (yaml_path; in a test run the
    working copy), where the focused
    non-Limber selection of the end-to-end run writes it
    (nonlimber_settings_scan.py --apply-selection); the class yaml
    likelihood/combo_3x2pt.yaml gives it only when the copy leaves it
    out. No person chooses it.

    Returns:
      the cap, an int.
    """
    project = Path(__file__).resolve().parents[2]
    cap = yaml_load_file(str(project / "likelihood" / "combo_3x2pt.yaml"))["lmax_nonlimber"]
    baseline = yaml_path(tests_dir=project / "tests", relative="EXAMPLE_EVALUATE2.yaml")
    example = yaml_load_file(str(baseline))
    block = example["likelihood"]["lsst_y1.combo_3x2pt"] or {}
    return int(block.get("lmax_nonlimber", cap))


def compare_caps():
    """Return the caps compared in addition to STUDY_CAP, in a fixed order.

    The MCMC cap, then the scan's reference caps; a cap equal to STUDY_CAP
    or to an earlier entry is left out (it is compared already).

    Returns:
      tuple of ints.
    """
    caps = []
    for cap in (selected_cap(), *SCAN_REFERENCE_CAPS):
        if cap != STUDY_CAP and cap not in caps:
            caps.append(cap)
    return tuple(caps)


# The quadratic biases b_2 of the five lens bins (LSST_B2_1 ... LSST_B2_5)
# are sampled, not fixed: the shared study (BiasStudy.configuration) sets
# each fiducial b_2 from the linear bias b_1 of the bin with the relation
# of Lazeyras et al. 2016 (arXiv:1511.01096, eq. 5.2),
#   b_2 = 0.412 - 2.143 b_1 + 0.929 b_1^2 + 0.008 b_1^3,
# and gives each a flat prior -3 < b_2 < 3. The 25 broad and 25 focused
# points (bias_points.npz) are seeded draws from that prior and from the
# local Fisher matrix around that fiducial.
study = BiasStudy(
    likelihood="lsst_y1.combo_3x2pt",
    survey_name="LSST Y1",
    # the names LSST_B1_1 ... LSST_B1_5 (b_1) and LSST_B2_1 ... LSST_B2_5
    # (b_2); tuple(...) collects the five f-strings of range(1, 6)
    linear_names=tuple(f"LSST_B1_{i}" for i in range(1, 6)),
    bias_names=tuple(f"LSST_B2_{i}" for i in range(1, 6)),
    # the number of jointly varied parameters: the 27 that example2
    # samples (cosmology, IA, b_1, photo-z shifts, shear calibrations)
    # plus the five b_2; the study stops when the count differs
    dimension=32,
    # A_s 10^9 normalization of the amplitude-bias prior of the 3x2pt
    # benchmark, (As_1e9/2.1) (b_1/b_1,fid)^2 <= 8 per lens bin; the
    # study stops when the benchmark's prior has another form
    amplitude=2.1,
    cap=STUDY_CAP,
    # nonlimber_accuracyboost (the radial-grid multiplier) when the
    # example yaml does not set it; the radial stage doubles it
    radial=1,
    # integration_accuracy of the Fisher stage (run with accuracyboost
    # 2), above the MCMC level so the finite-difference derivatives
    # carry little quadrature noise
    fisher_integration=4,
    # the interface function that returns the sizes of the shear,
    # galaxy-shear and clustering blocks of the data vector
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
    compare_caps=compare_caps(),
)
# Module-level names of three study methods, imported by the unit
# tests of test_nonlimber.py.
configuration = study.configuration
model_at_center = study.model_at_center
prediction = study.prediction


# The angular-window stage (--bias-study windows and redraw-windows):
# it splits w(theta) and C_l^gg at k_cut/D(z) for every lens bin.
# BiasStudy.main offers the stage only when it receives this method.
windows_stage = study.windows_stage
# The published study (README, the quadratic-bias engine study):
# --seed-published reads its inputs, --install refreshes its records.
# In a run of run_end_to_end.sh the run's copy of the folder (RUN/tests/,
# baseline_yamls.test_output), which --install then writes.
PUBLISHED = Path(test_output(
    tests_dir=Path(__file__).resolve().parents[1],
    relative="data_vector/figures/nonlimber_bias250",
))


def main(u, ci, argv):
    """Run one stage of the bias study, the one --bias-study names.

    test_nonlimber.py calls this function when it is started with
    --bias-study; BiasStudy.main parses the arguments and runs the stage.

    Arguments:
      u    = the project's cocoa_test_utils module (frozen inputs,
             model construction).
      ci   = the loaded compiled interface, cosmolike_lsst_y1_interface.
      argv = the command-line arguments after the script name, e.g.
             ["--bias-study", "compare", "--output", "FOLDER", "--mpi"].

    Side effects:
      writes the records and figures of the stage into --output; with
      redraw-comparison --install, also into PUBLISHED.
    """
    study.main(
        u=u,
        ci=ci,
        argv=argv,
        windows_stage=windows_stage,
        plot_windows=plot_windows,
        published=PUBLISHED,
    )
