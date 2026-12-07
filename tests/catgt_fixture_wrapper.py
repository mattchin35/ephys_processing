"""Stand-in for the CatGT executable that checks the profile without filtering."""

from pathlib import Path
import sys

import numpy as np


def main(arguments: list[str]) -> int:
    """Accept individual CatGT argument strings and return the process status.

    Read sample-major 384-channel int16 counts at 30 kHz. Emit unchanged AP
    counts and every twelfth row as LF at 2.5 kHz in the native folder layout.
    """
    assert {
        "-g=0", "-t=0", "-prb_fld", "-out_prb_fld", "-prb=0",
        "-ap", "-lf", "-no_auto_sync", "-startsecs=0",
        "-apfilter=butter,12,300,10000", "-lffilter=butter,12,1,500",
        "-loccar_um=40,160", "-gfix=0.4,0.10,0.02", "-ap2lf_dwnsmp=12",
    } <= set(arguments)
    assert "-no_tshift" not in arguments
    options = dict(token.split("=", maxsplit=1) for token in arguments if "=" in token)
    run_name = options["-run"] + "_g0"
    probe_name = run_name + "_imec0"
    staged = Path(options["-dir"]) / run_name / probe_name / f"{run_name}_t0.imec0.ap.bin"
    output_root = Path(options["-dest"])
    destination = output_root / f"catgt_{run_name}" / probe_name
    print(f"Fixture staged input: {staged}")
    print(f"Fixture output directory: {output_root}")
    destination.mkdir(parents=True, exist_ok=False)
    counts = np.fromfile(staged, dtype="<i2").reshape(-1, 384)
    metadata = dict(
        line.split("=", maxsplit=1)
        for line in staged.with_suffix(".meta").read_text(encoding="ascii").splitlines()
    )
    if np.any(counts == round(12345 * 0.195 / 3.02734375)):
        Path("CatGT.log").write_text("CatGT fixture 1.0\nTest run failed\n", encoding="ascii")
        return 9
    for band, frames, rate, saved in (
        ("ap", counts, 30000, "384,0,0"),
        ("lf", counts[::12], 2500, "0,384,0"),
    ):
        output = destination / f"{run_name}_tcat.imec0.{band}.bin"
        frames.tofile(output)
        values = metadata | {
            "fileName": str(output), "fileSizeBytes": str(frames.nbytes),
            "fileTimeSecs": str(len(frames) / rate), "imSampRate": str(rate),
            "snsApLfSy": saved, "firstSample": "0",
        }
        output.with_suffix(".meta").write_text(
            "".join(f"{key}={value}\n" for key, value in values.items()),
            encoding="ascii",
        )
    Path("CatGT.log").write_text("CatGT fixture 1.0\nComplete\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
