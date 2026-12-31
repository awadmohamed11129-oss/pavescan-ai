"""Put what the camera saw next to what the car felt.

A finding is tagged when the phone's motion agrees with it:

- "felt": a bump arrived as the wheels reached a pothole, broken patch or
  cross crack. Long cracks run between the wheels, so silence about them means
  nothing and they are never tagged.
- "avoided": the driver swerved around a pothole or broken patch.

Agreement is extra evidence, never proof, and no tag is never evidence that a
finding is wrong: the wheels may simply have missed it.
"""

from __future__ import annotations

import numpy as np

# A finding is photographed a few metres before the wheels reach it.
LOOKAHEAD_M = 8.0
BUMP_WINDOW_M = (0.0, 20.0)
# Drivers start to steer before the hole, sometimes before the frame we kept.
SWERVE_WINDOW_M = (-15.0, 15.0)
_JOLTS = {"Pothole", "Alligator_Crack", "Transverse_Crack"}
_WORTH_AVOIDING = {"Pothole", "Alligator_Crack"}


def tag_findings(
    defects: list[dict], frames: list[dict], events: list[dict]
) -> list[dict]:
    """Copies of defects with ``motion`` ("felt" / "avoided") where they agree.

    frames: manifest frames of ONE phone video. Each event backs at most one
    finding, the closest to where the wheels should have been.
    """
    out = [dict(d) for d in defects]
    if not frames:
        return out
    t = np.array([f["media_t"] for f in frames])
    dist = np.array([f["cum_dist_m"] for f in frames])
    at = {f["file"]: f["cum_dist_m"] for f in frames}
    for e in events:
        if e["video_s"] is None or not t[0] <= e["video_s"] <= t[-1] + 2:
            continue
        bump = e["kind"] == "bump"
        kinds, (lo, hi) = (
            (_JOLTS, BUMP_WINDOW_M) if bump else (_WORTH_AVOIDING, SWERVE_WINDOW_M)
        )
        where = float(np.interp(e["video_s"], t, dist))
        near = [
            (abs(where - at[d["best_frame"]] - LOOKAHEAD_M), i)
            for i, d in enumerate(out)
            if d["class_name"] in kinds
            and not d.get("manhole_suspect")
            and "motion" not in d
            and lo <= where - at[d["best_frame"]] <= hi
        ]
        if near:
            out[min(near)[1]]["motion"] = "felt" if bump else "avoided"
    return out
