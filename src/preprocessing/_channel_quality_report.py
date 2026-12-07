"""Write the channel-quality artifact format shared by Open Ephys workflows."""

from collections import Counter
import csv
import json
from pathlib import Path
from typing import Any


QUALITY_CSV_FILENAME = "channel_quality.csv"
QUALITY_JSON_FILENAME = "channel_quality.json"


def write_channel_quality_report(
    output_folder: Path,
    channel_records: list[dict[str, Any]],
    bad_channel_ids: list[str],
    settings: dict[str, Any],
    *,
    identity_columns: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Write CSV and JSON in channel-record order and return metadata and both Paths.

    The output folder Path must exist. Each row dict holds a string channel ID
    and label, a Boolean inside_brain flag, x/y coordinates in micrometers, and
    any additional identity fields named in identity_columns. Bad channel IDs
    are strings. Settings supply detector parameters, with durations in seconds.
    """
    json_path = output_folder / QUALITY_JSON_FILENAME
    csv_path = output_folder / QUALITY_CSV_FILENAME
    metadata = {
        "output_file": json_path.name,
        **settings,
        "bad_channel_ids": bad_channel_ids,
        "counts": dict(sorted(Counter(row["label"] for row in channel_records).items())),
        "inside_brain_definition": "inside_brain is false only when label == 'out'",
        "channels": channel_records,
    }
    json_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    csv_columns = ("channel_id", "label", "is_good", "inside_brain", "x_um", "y_um", *identity_columns)
    with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=csv_columns)
        writer.writeheader()
        writer.writerows({**row, "is_good": row["label"] == "good"} for row in channel_records)

    return {**metadata, "channel_quality_path": json_path, "channel_quality_csv_path": csv_path}
