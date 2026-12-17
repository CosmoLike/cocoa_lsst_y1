"""Check the project's scale-cut mask against covariance rows.

The M1 mask marks measured bins; this test preserves their
galaxy and shear row identities after excluded pairs are removed.

Run from Cocoa/:

  python -m pytest projects/lsst_y1/tests/covariance/test_fom_mask.py
"""

from pathlib import Path

import numpy as np

from shared_test_units.covariance_fom_and_checks import _rows


def test_lsst_retained_mask_keeps_observable_identity():
    """The shipped mask maps retained galaxy–shear pairs without changing bins."""
    project = Path(__file__).resolve().parents[2]
    mask_file = project / "tests/frozen/data/lsst_y1_M1_GGLOLAP0.05.mask"
    # Column zero is the native row index; column one selects the bin.
    # Sixty observable rows each have 26 angular bins in this mask.
    mask_table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(1560))
    mask = mask_table[:, 1].astype(bool)
    all_pairs = []
    for lens in range(5):
        for source in range(5):
            all_pairs.append((lens, source))
    native = _rows(
        lenses=5,
        sources=5,
        ggl=all_pairs,
        space="real",
    )
    included = []
    for pair_index, pair in enumerate(all_pairs):
        first = (30 + pair_index) * 26
        if np.any(mask[first:first + 26]):
            included.append(pair)
    measured = _rows(
        lenses=5,
        sources=5,
        ggl=included,
        space="real",
    )
    assert (60, 3) == native.shape
    assert 1560 == mask.size
    lookup = {}
    for index, row in enumerate(measured):
        lookup[tuple(row)] = index
    mapped = []
    for row in np.flatnonzero(mask):
        observable, angular = divmod(int(row), 26)
        identity = tuple(native[observable])
        assert identity in lookup
        mapped.append(lookup[identity] * 26 + angular)
    assert len(mapped) == len(set(mapped))
    assert len(included) < len(all_pairs)
