"""Check that the LSST Y1 compiled interface controls C diagnostics.

The C code reports through one logger, log_log of log.c, which prints a
message only when its level is at or above the current threshold. The
levels are 0 trace, 1 debug, 2 info, 3 warn, 4 error and 5 fatal. The
Python setters ci.set_log_level_info and ci.set_log_level_debug set that
threshold. The shared check (shared_test_units/interface_logging.py)
switches info, debug, info and sends one probe message at each level
through the C logger: at info the trace and debug probes must be
filtered out, at debug only the trace probe.

Why: a user silences or shows C diagnostics through these setters. A
failure prints the captured output and means that a setter does not
reach the logger the C code calls.

Run from the Cocoa/ folder (start_cocoa.sh sourced):

    python -m pytest -s ./projects/lsst_y1/tests/data_vector/test_interface_logging.py

COCOA_TEST_INTERFACE_DIR=FOLDER tests the build in FOLDER instead of the
one in projects/lsst_y1/interface/.
"""

import os
from pathlib import Path
import sys

# shared_test_units resolves because tests/conftest.py puts cosmolike_core
# on the import path before pytest imports this module
from shared_test_units.interface_logging import assert_compiled_log_level_setters


def test_compiled_log_level_setters(capfd):
    """The project setters must filter messages from its compiled logger.

    Arguments:
      capfd = pytest fixture that captures what the process writes to its
              file descriptors 1 and 2 (stdout and stderr). C code writes
              there directly, past Python's sys.stdout and sys.stderr, so
              only a descriptor-level capture sees the C log lines.
    """
    # A private build can be selected explicitly or supplied on PYTHONPATH.
    # Use the installed extension only if neither route selects a build.
    selected = os.environ.get("COCOA_TEST_INTERFACE_DIR")
    # The folder goes on the import path only for this import. The
    # finally block writes the saved entries back: sys.path[:] = original
    # replaces the contents of the same list object, so later imports in
    # this pytest process see the original path.
    original = sys.path.copy()
    try:
        if selected:
            sys.path.insert(0, selected)
        else:
            project = Path(__file__).resolve().parents[2]
            sys.path.append(str(project / "interface"))
        import cosmolike_lsst_y1_interface as ci
    finally:
        sys.path[:] = original

    # Python imports a module once per process and then reuses it: when
    # another test of this pytest run imported the interface first, the
    # import above returned that copy. This check stops a test that would
    # otherwise examine another build than the one selected.
    if selected:
        actual = Path(ci.__file__).parent.resolve()
        expected = Path(selected).resolve()
        assert actual == expected, f"Loaded {actual}, expected {expected}"
    assert_compiled_log_level_setters(ci=ci, capfd=capfd)
