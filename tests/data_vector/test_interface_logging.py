"""Check that the LSST Y1 compiled interface controls C diagnostics."""

import os
from pathlib import Path
import sys

from shared_test_units.interface_logging import assert_compiled_log_level_setters


def test_compiled_log_level_setters(capfd):
    """The project setters must filter messages from its compiled logger."""
    # A private build can be selected explicitly or supplied on PYTHONPATH.
    # Use the installed extension only if neither route selects a build.
    selected = os.environ.get("COCOA_TEST_INTERFACE_DIR")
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

    if selected:
        actual = Path(ci.__file__).parent.resolve()
        expected = Path(selected).resolve()
        assert actual == expected, f"Loaded {actual}, expected {expected}"
    assert_compiled_log_level_setters(ci=ci, capfd=capfd)
