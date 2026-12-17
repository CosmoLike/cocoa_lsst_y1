"""Check the four grid refinements of the grid checks.

Each refinement r multiplies the intervals of one grid on top of the
global accuracyboost (pk_z, pk_k, lensing_efficiency, fastpt). The checks:
  1. node counts at r = 1 for accuracyboost 1, 2, 3, and at accuracyboost 2
     for each r;
  2. invalid values stop with a message naming the key (C setters run in
     a separate interpreter);
  3. on the frozen 3x2pt TATT configuration r = 1, 8, 1 (A/B/A) gives two
     identical vectors and a different one between.

Why: the grid checks raise one grid at a time with these keys, so each
key must act on its own grid, on top of the boost, and leave no state
behind. A failure names the key, the boost and the node count or the
vector that differs.

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_grid_refinements.py
"""

import os
from pathlib import Path
import sys

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cocoa_test_utils as u
from shared_test_units.grid_refinements import build_grid_tests

_suite = build_grid_tests(u=u, project=Path(__file__).resolve().parents[2].name)
test_python_pk_z_grid_transition = _suite["transition"]
test_boost_still_raises_every_grid = _suite["boost"]
test_python_refinement_rejects_invalid = _suite["python_invalid"]
test_c_refinement_rejects_invalid = _suite["native_invalid"]
test_refinements_leave_no_state = _suite["restore"]
