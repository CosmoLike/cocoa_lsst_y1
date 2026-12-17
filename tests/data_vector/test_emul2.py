"""EMUL2 frozen-regression, repeatability and prediction-accuracy checks.

EMUL2 supplies the theory spectra and background with trained emulators;
CosmoLike computes the prediction and the likelihood.
  - E1/E3: at the frozen shear and 3x2pt fiducials, chi2 within the
    regression tolerance of the stored EMUL2 score; E2/E4: repeatability
    after nine other cosmologies.
  - E5: tests/compare_emulator_camb.py per probe, 25 broad and 25 focused
    points, scored with delta_chi2 = (m_EMUL2 - m_CAMB)^T C^-1
    (m_EMUL2 - m_CAMB); outputs under chains/hybrid_emulator_tests/.
  - TestEmul2YamlsUseOnlyEmulators and TestBenchmarkTables need no model.
The yaml checks read the baseline copies in tests/baseline_yamls/;
--yamls FOLDER reads another folder with the same layout (the project
folder tests the user's examples). E1-E4 read the frozen EMUL2
configurations of tests/frozen/, and E5 and the benchmark-table checks
read tests/fisher_reference/.

A failure of E1-E4 means that the emulated likelihood moved from its
frozen score or depends on the evaluations before it; a failure of a
yaml or table check names the file and the condition it breaks. E5
reports large distances without failing; it fails when a point table
lacks rows, a CAMB prediction is missing, or no valid vector remains.

To run (from the Cocoa/ folder, start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_emul2.py \
      [--yamls ./projects/lsst_y1] [-k only_emulators | -k TestBenchmarkTables]
"""

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u
from shared_test_units.small_suites import build_emul2_tests

def _load_interface():
    import cosmolike_lsst_y1_interface as ci
    return ci


# The published Evaluate and MCMC examples use these numbered files.
RUNTIME_FILES = (
    [f"EXAMPLE_EMUL2_EVALUATE{i}.yaml" for i in range(1, 4)]
    + [f"mcmc/EXAMPLE_EMUL2_MCMC{i}.yaml" for i in range(1, 5)]
)
(
    TestEmul2YamlsUseOnlyEmulators,
    test_emul2_runtime_providers,
    TestBenchmarkTables,
    TestEmul2Advisory,
    TestHybridEmulator,
) = build_emul2_tests(
    u,
    test_file=__file__,
    interface_loader=_load_interface,
    runtime_files=RUNTIME_FILES,
    e5_benchmarks=(("shear", "fisher_reference"),
                   ("3x2pt", "fisher_reference/3x2pt")),
    e5_tables=(("prior_25_joint.txt", 25), ("focused_25_joint.txt", 25)),
    yaml_folders=(".", "mcmc", "min", "prof", "poly"),
    cmb_provider_file="mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
    fixed_focused_params=u.TATT_POINT,
)

if __name__ == "__main__":
    unittest.main(verbosity=2)
