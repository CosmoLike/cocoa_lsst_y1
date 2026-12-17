"""Redraw the README figures and write its result tables from one test run.

A finished run of run_end_to_end.sh (its folder, or the RUN.tar.xz a
cluster job returns) holds every record of the tests. This driver lists
the lsst_y1 README's figures (FIGURES) and result tables (TABLES); the
shared module external_modules/code/cosmolike_core/shared_test_units/
readme_results.py redraws the figures from the run's records and writes
every table into one file, README_results.md. Its docstring explains the
output folder and the table markers of the README.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python projects/lsst_y1/tests/data_vector/update_readme_results.py \\
        --run RUN.tar.xz

    # then, after reviewing chains/readme_results/<run>/README_results.md:
    python projects/lsst_y1/tests/data_vector/update_readme_results.py \\
        --run projects/lsst_y1/chains/data_vector_tests/<run> --install

--install copies the figures into tests/data_vector/ and replaces every
marked table of tests/data_vector/README.md; git diff shows the change.
The records themselves are published by publish_run.sh.
"""

import os

# OpenMP reads this when the compiled libraries load; the producers that
# import cosmolike start as separate processes and inherit it.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")

import sys

# The tests folder is not a package; the harness puts cosmolike_core on
# the import path.
TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TESTS_DIR)
import cocoa_test_utils as u  # noqa: F401  (sets the import path)

from shared_test_units.readme_results import Figure, Table, main
from shared_test_units import readme_tables_grids as grids
from shared_test_units import readme_tables_native as native
from shared_test_units import readme_tables_nonlimber as nonlimber
from shared_test_units import readme_tables_w0wa_fom as w0wa_fom
from shared_test_units import readme_tables_check_grids as check_grids

# The project's binding of the quadratic-bias study, in this folder (the
# first entry of the import path when the driver runs as a script); its
# study object and caps give the values of the check-values table.
import nonlimber_bias

PROJECT_DIR = os.path.dirname(TESTS_DIR)
# The producers, relative to the Cocoa folder.
DATA_VECTOR = "projects/lsst_y1/tests/data_vector"
CORE = "external_modules/code/cosmolike_core"

BIAS_FOLDER = "nonlimber_bias250"
LIKELIHOODS = {
    "shear": "lsst_y1.cosmic_shear",
    "3x2pt": "lsst_y1.combo_3x2pt",
}

# Every README figure: its path under tests/data_vector/ and the producer
# that redraws it from the run's records ({tests} = RUN/tests, {run} = the
# run folder, {figure} = the output image, {folder} = its folder). A figure
# without a command needs a model; the run's own drawing is copied.
FIGURES = (
    Figure("figures/test_points.png",
           (f"{DATA_VECTOR}/plot_test_points.py", "--output", "{folder}")),
    Figure("figures/test_points_w0wa.png",
           (f"{DATA_VECTOR}/plot_test_points.py", "--output", "{folder}")),
    Figure("figures/native_integration_candidates.png",
           (f"{DATA_VECTOR}/generate_native_integration_figure.py",
            "{tests}/data_vector/figures", "--output", "{folder}")),
    Figure("figures/nonlimber_tolerance_points.png",
           (f"{DATA_VECTOR}/plot_nonlimber_points.py", "--output", "{folder}")),
    Figure("figures/nonlimber_bias_points.png",
           (f"{DATA_VECTOR}/plot_nonlimber_points.py", "--output", "{folder}")),
    Figure(f"figures/{BIAS_FOLDER}/bias_comparison.png",
           (f"{DATA_VECTOR}/test_nonlimber.py", "--bias-study", "redraw-comparison",
            "--output", "{folder}"),
           inputs=(f"figures/{BIAS_FOLDER}",)),
    Figure(f"figures/{BIAS_FOLDER}/clustering_windows.png",
           (f"{DATA_VECTOR}/test_nonlimber.py", "--bias-study", "redraw-windows",
            "--output", "{folder}"),
           inputs=(f"figures/{BIAS_FOLDER}",)),
    Figure("figures/accuracy_grid_scans.png",
           (f"{DATA_VECTOR}/plot_accuracy_grid_scans.py",
            "--input", "{tests}/data_vector/figures", "--prefix", "accuracy_grid_",
            "--output", "{folder}")),
    Figure("figures/nmodels_points.png",
           (f"{DATA_VECTOR}/plot_nmodels_points.py", "--output", "{folder}")),
    Figure("figures/accuracy_nmodels75_example2_seed137.png",
           ("projects/lsst_y1/tests/generate_frozen_reference.py",
            "--plot-nmodels", "example2", "--output", "{figure}")),
    Figure("figures/lcdm_w0wa_space.png",
           (f"{DATA_VECTOR}/plot_lcdm_w0wa_space.py", "--output", "{figure}",
            "--lcdm-points", "{tests}/nmodels_focused_example2.npz",
            "--lcdm-contours", "{tests}/fisher_reference/3x2pt/lcdm_accuracy_contours.json",
            "--fisher", "{tests}/fisher_reference/mcmc_w0wa/3x2pt")),
    Figure("w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png",
           (f"{DATA_VECTOR}/plot_lcdm_w0wa_accuracy.py",
            "--w0wa-record", "{tests}/data_vector/w0wa_accuracy/3x2pt/results.json",
            "--output", "{figure}")),
    Figure("w0wa_accuracy/cosmolike_postprocessing_shear.png",
           (f"{DATA_VECTOR}/plot_cosmolike_postprocessing.py",
            "--records", "{tests}/data_vector/w0wa_accuracy", "--output", "{folder}")),
    Figure("w0wa_accuracy/cosmolike_postprocessing_3x2pt.png",
           (f"{DATA_VECTOR}/plot_cosmolike_postprocessing.py",
            "--records", "{tests}/data_vector/w0wa_accuracy", "--output", "{folder}")),
    # copies of the E5 runs' Fisher figures (fisher_region.py publish)
    Figure("figures/emulator_precision.png",
           source="e5_shear/fisher/emulator_fisher.png"),
    Figure("figures/emulator_precision_3x2pt.png",
           source="e5_3x2pt/fisher/emulator_fisher.png"),
    # drawn with a model by run_frozen_regression.sh
    Figure("figures/photoz_zmid_dxi.png"),
    Figure("figures/photoz_interp_dxi.png"),
    Figure("figures/scale_cut_responses.png",
           (f"{DATA_VECTOR}/test_scale_cut_diagnostics.py", "--redraw", "{figure}"),
           inputs=("figures/scale_cut_responses.npz",)),
    Figure("figures/hmcode2020_vs_ee2.png",
           (f"{DATA_VECTOR}/test_matter_power.py", "--redraw", "{folder}"),
           inputs=("figures/nonlinear_example1.txt", "figures/nonlinear_example2.txt")),
    Figure("figures/fastpt_grid_comparison.png",
           (f"{CORE}/shared_test_units/plot_fastpt_sweep.py",
            "{tests}/data_vector/figures/fastpt_grid_comparison.json", "{figure}")),
    Figure("figures/ee2_modifications/ee2_modifications.png",
           (f"{DATA_VECTOR}/test_matter_power.py", "--redraw-ee2", "{folder}"),
           inputs=("figures/ee2_modifications",)),
)

# Every result table of the README, in README order, by the key of its
# marker line <!-- results: KEY -->.
TABLES = (
    # The extended rows include integration_accuracy, which the Fisher
    # columns raise.
    Table("recommended_settings", native.table_recommended_settings,
          {"likelihoods": LIKELIHOODS, "rows": native.EXTENDED_TABLE1_ROWS}),
    Table("native_integration", native.table_native_integration),
    Table("nonlimber_recommended", nonlimber.table_recommended_nonlimber),
    # The project's values of the settings that the shared tables of the
    # quadratic-bias study name by role (study cap, example's cap, ...).
    Table("nonlimber_check_values", check_grids.table_project_values,
          {"study": nonlimber_bias.study,
           "example_cap": nonlimber_bias.selected_cap(),
           "scan_caps": nonlimber_bias.SCAN_REFERENCE_CAPS}),
    Table("limber_every_multipole", nonlimber.table_limber_everywhere),
    Table("nonlimber_settings_scan", nonlimber.table_settings_scan),
    Table("joint_refinement", nonlimber.table_joint_refinement),
    Table("joint_refinement_boundary", nonlimber.table_joint_boundary),
    Table("bias_engines", nonlimber.table_bias_engines, {"bias_folder": BIAS_FOLDER}),
    # The radial endpoint checks (Table 10) are not listed: the end-to-end
    # run logs its pytest steps in quiet mode, which names failed tests
    # only; readme_tables_nonlimber.table_endpoint_checks needs a log
    # written with pytest -rA.
    Table("radial_grid_density", nonlimber.table_radial_density),
    Table("pk_z_nodes", grids.table_pk_z_nodes),
    Table("pk_k_nodes", grids.table_pk_k_nodes),
    Table("lensing_efficiency", grids.table_lensing_efficiency),
    Table("fastpt_grids", grids.table_fastpt_grids),
    Table("nmodels_settings", native.table_nmodels_settings,
          {"likelihoods": LIKELIHOODS}),
    Table("cost_search", native.table_cost_search),
    # The reference rows give the settings of the two references.
    Table("native_w0wa", w0wa_fom.table_native_w0wa, {"reference_rows": True}),
    Table("w0wa_scan_settings", w0wa_fom.table_w0wa_scan_settings),
    Table("w0wa_selected", w0wa_fom.table_w0wa_selected,
          {"candidate_table": 20}),
    Table("emul2_caps", w0wa_fom.table_emul2_caps),
    Table("emul2_distances", w0wa_fom.table_emul2_distances),
    # The ladder-fixed rows list the settings every rung of the FoM ladder
    # keeps; the power column gives the wavenumber range of each rung.
    Table("fisher_controls", w0wa_fom.table_fisher_controls,
          {"likelihoods": LIKELIHOODS, "ladder_fixed": True}),
    Table("fom_ladder", w0wa_fom.table_fom_ladder, {"power_column": True}),
    Table("stencil_exits", w0wa_fom.table_stencil_exits),
    Table("photoz_conventions", grids.table_photoz_conventions),
    Table("hmcode2020_vs_ee2", grids.table_hmcode2020_vs_ee2),
    Table("fastpt_grid_accuracy", grids.table_fastpt_grid_accuracy),
)


if "__main__" == __name__:
    sys.exit(main(project_dir=PROJECT_DIR, figures=FIGURES, tables=TABLES))
