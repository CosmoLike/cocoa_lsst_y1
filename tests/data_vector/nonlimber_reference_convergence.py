"""Check the convergence of the non-Limber reference in cap and radial grid.

The non-Limber settings scan scores every setting against cap 800 with
both early exits off at the example's nonlimber_accuracyboost. This
script asks whether that reference still moves in the cap or the radial
grid: every cell is one cap of CAPS and one boost of BOOSTS, early exits
off, other settings at the example's MCMC values. The points are the
N_SELECTED broad points with the largest cap-600-against-cap-800 delta chi2
in the committed broad settings-scan record. The record reports numbers
only: no limit is applied.

Output: a text record in --output-dir (default
projects/lsst_y1/chains/nonlimber_reference_convergence/); the
largest-cap cells go to the reference store.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    OMP_NUM_THREADS=5 python \\
        projects/lsst_y1/tests/data_vector/nonlimber_reference_convergence.py \\
        --dry-run
    OMP_NUM_THREADS=5 mpirun -n 2 --oversubscribe --bind-to none \\
        python -m mpi4py \\
        projects/lsst_y1/tests/data_vector/nonlimber_reference_convergence.py \\
        --mpi
"""


import os

# Set thread controls before the project harness imports compiled libraries.
os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nonlimber_settings_scan as scan

# Other survey scripts import these helpers from this file. Keeping the
# names here lets those scripts use the same settings as this command.
from shared_test_units.nonlimber_scans import (
    CAPS,
    BOOSTS,
    CORNER,
    STORED_CAP,
    N_SELECTED,
    SMALLEST_CAP,
    LARGEST_GRID_FACTOR,
    REFERENCE_RECORDED_KEYS as RECORDED_KEYS,
    RECORD_NAME,
    RECORD_POINTS_PREFIX,
    RECORD_STABILITY_PREFIX,
    ReferenceConvergence,
)


_driver = ReferenceConvergence(
    scan=scan,
    project_name="lsst_y1",
    source_file=__file__,
    module_doc=__doc__,
)
# These method names expose the configured scan to project tests and plots.
project_name = _driver.project_name
cell_text = _driver.cell_text
read_stability_record = _driver.read_stability_record
select_rows = _driver.select_rows
grid_cells = _driver.grid_cells
check_cells = _driver.check_cells
apply_cell = _driver.apply_cell
apply_production = _driver.apply_production
vector_at = _driver.vector_at
check_tolerances = _driver.check_tolerances
check_leftover_state = _driver.check_leftover_state
check_applied = _driver.check_applied
scan_point = _driver.scan_point
delta_chi2 = _driver.delta_chi2
reference_key = _driver.reference_key
score_column = _driver.score_column
peak_memory_gb = _driver.peak_memory_gb
value_columns = _driver.value_columns
write_record = _driver.write_record
summarize = _driver.summarize
dry_run = _driver.dry_run
main = _driver.main


if __name__ == "__main__":
    sys.exit(main())
