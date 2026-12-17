"""Check ownership of loaded measurements, baryon PCs and FAST-PT tables.

A notebook can switch the measurement binning, the baryon PCs or the
FAST-PT tables (native C or installed from Python) in one process; each
switch must keep the prediction valid or stop with a message that names
the fix. Ownership means that the library records what each table
belongs to (the binning the measurements were read with, the PCs of the
current model, the producer of a FAST-PT table) and refuses a
computation when that no longer matches.

Each sequence starts from the example2 frozen configuration and
compares with that process's own baseline vector, bit for bit. Each runs
in its own interpreter (this file started as a script with the sequence
name), because the native library exits the process on a missing or
out-of-date state. A failure prints the worker's output: a refusal that
did not happen means a prediction was computed from mismatched state; a
restored state that differs from the baseline means a switch left state
behind.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_cache_transitions.py
"""

from pathlib import Path
import sys

# The shared cache checks run this file in a separate interpreter for
# native calls that intentionally abort on mismatched state.
sys.path.insert(0, str(Path(__file__).resolve().parents[4] /
                       "external_modules/code/cosmolike_core"))
from shared_test_units.cache_transition_suite import (
    build_cache_transition_test,
    run_sequence,
)


def _load_interface():
    import cosmolike_lsst_y1_interface as ci
    return ci


test_native_cache_transition = build_cache_transition_test(__file__)


if __name__ == "__main__":
    run_sequence(
        sys.argv[1],
        tests_dir=Path(__file__).resolve().parents[1],
        interface_loader=_load_interface,
        thread_variable="OMP_NUM_THREADS",
    )
