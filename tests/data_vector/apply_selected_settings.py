"""Write the settings a selection chose into a yaml, keeping its comments.

A test run writes no yaml of the repository. Each selection writes its
choice into the run's working copies of the baseline yamls (apply_working);
at the end the run compares them with the baseline yamls (compare_yamls)
and writes recommended_settings.tsv. The user applies that report to the
project yamls with --from-report (apply_report). Baseline yamls are never
written here (apply_settings refuses them).

The yaml is edited as text, so comments and other lines stay: a stated
key gets its new value on its own line, a missing key is added at the end
of the block with a one-line comment. The result is read back with Cobaya's
yaml reader and must hold the chosen values; otherwise nothing is written.
Each change prints one line and the unified diff; change_log gets one
tab-separated line per key (file, block, key, old, new, selection). In
report mode (write=False) the lines start with "RECOMMENDED" and no yaml
is written.

Applying a report, from the Cocoa/ folder (no model, no scan):

    python projects/lsst_y1/tests/data_vector/apply_selected_settings.py \\
        --from-report RUN_FOLDER/recommended_settings.tsv \\
        [--change-log RUN_FOLDER/yaml_changes.tsv]

A file whose current value changed after the run is left unchanged, with a
message naming the key and the three values; the command then exits with
status 1 and the line stays in the report, to apply by hand.
"""

from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
PROJECT = SCRIPT.parents[2]
sys.path.insert(0, str(SCRIPT.parents[4] / "external_modules/code/cosmolike_core"))

from shared_test_units import survey_reporting as survey_settings
# Other survey scripts import these helpers from this file. Keeping the
# names here lets those scripts use the same settings as this command.
from shared_test_units.survey_reporting import (
    WORKING_EXCLUDED, WORKING_BENCHMARKS, WORKING_REPORT_COLUMNS, DELETED,
    apply_settings, apply_working, compare_yamls, format_value,
)

from shared_test_units.survey_reporting import PINNED_EXCLUDED, apply_defaults, pinned_blocks


def apply_report(report, change_log=None, project=None):
    """Keep the w0wa examples under their own selection when applying a report."""
    if project is None:
        project = PROJECT
    return survey_settings.apply_report(
        report=report, change_log=change_log, project=project,
        separate_examples=WORKING_EXCLUDED,
    )


def main():
    """Run the settings CLI for this project's working copies."""
    return survey_settings.main(script=SCRIPT, separate_examples=WORKING_EXCLUDED)


if __name__ == "__main__":
    raise SystemExit(main())
