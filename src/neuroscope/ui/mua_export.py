"""Explicit, non-overwriting exports of project-owned MUA results."""

from __future__ import annotations

import csv
from pathlib import Path

from ..mua_artifacts import MUAArtifactStore


def export_mua_csv(
    destination: Path, store: MUAArtifactStore, entries: list[dict[str, object]]
) -> None:
    """Export complete scientific samples in long form, retaining source identity."""
    if not entries:
        raise ValueError("Select at least one MUAtrace to export.")
    created = False
    try:
        with destination.open("x", encoding="utf-8", newline="") as stream:
            created = True
            writer = csv.writer(stream)
            writer.writerow(("execution_id", "artifact_reference", "label",
                             "original_sample_index", "matlab_window_time_s",
                             "mua", "units"))
            for entry in entries:
                with store.open(str(entry["artifact_reference"])) as artifact:
                    start = int(entry["sample_start"])
                    for offset in range(0, artifact.mua.size, 65536):
                        stop = min(offset + 65536, artifact.mua.size)
                        writer.writerows(
                            (entry["execution_id"], entry["artifact_reference"], entry["label"],
                             start + i, artifact.times_so[i], artifact.mua[i], entry["units"])
                            for i in range(offset, stop)
                        )
    except Exception:
        if created:
            destination.unlink(missing_ok=True)
        raise
