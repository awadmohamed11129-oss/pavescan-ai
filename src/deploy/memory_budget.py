"""Whether this box can survive one live ensemble inference.

The app has two costs and they are nearly two orders of magnitude apart. Browsing
the bundled demo — every page, every figure, the report — peaks at **410 MB and
loads no ML runtime at all**. Running the ensemble on one uploaded photo peaks at
**1823 MB**. Both measured 2026-09-03 on `deploy/lite-2026-09` with
`scripts/bench_memory.py`; the JSON is in `deploy/bench/`.

Streamlit Community Cloud documents "Memory: 690MB minimum, 2.7GBs maximum"
(docs.streamlit.io, *Manage your app › App resources and limits*, read
2026-09-03). Which end of that range a given container gets is not something the
app can find out or choose. So on the floor of that range the demo fits with room
to spare and one upload does not fit at all — and when it does not fit, the
process is killed, which takes the demo down with it for everyone.

This module exists so that outcome is a sentence instead of a crash. It is OFF
unless `PAVESCAN_MEMORY_BUDGET_MB` is set, or the app is running on Streamlit
Community Cloud, where the documented 690 MB floor is assumed. Local, Docker and
Oracle behave exactly as they did before this file existed.
Nothing here changes a detection, a figure, or an output.
"""

from __future__ import annotations

import os
from pathlib import Path

# Peak RSS of the "browse the demo, then run one photo through the default
# ensemble" path, measured end to end rather than estimated from model sizes.
# Source: deploy/bench/mem-lite-2026-09-03.json, scenario "inference".
MEASURED_INFERENCE_PEAK_MB = 1823

# Headroom over the measured peak. The measurement is one photo at 2560x1440 on
# one machine; a larger upload costs more, and a container that reaches its
# limit is killed rather than slowed. 15 % is the smallest margin worth calling
# a margin.
SAFETY_FACTOR = 1.15

BUDGET_ENV = "PAVESCAN_MEMORY_BUDGET_MB"

# Community Cloud checks every app out under this folder. Assuming its memory
# floor there means a visitor's upload cannot take the demo down even when
# nobody has set the budget by hand. Setting the budget still overrides it.
COMMUNITY_CLOUD_ROOT = "/mount/src/"
COMMUNITY_CLOUD_FLOOR_MB = 690


def on_community_cloud() -> bool:
    return Path(__file__).resolve().as_posix().startswith(COMMUNITY_CLOUD_ROOT)


def budget_mb() -> int | None:
    """The deployment's declared memory budget, or None when it declared none."""
    raw = os.environ.get(BUDGET_ENV, "").strip()
    if not raw:
        return COMMUNITY_CLOUD_FLOOR_MB if on_community_cloud() else None
    try:
        value = int(float(raw))
    except ValueError:
        # A malformed budget must not disable inference silently — an unreadable
        # setting is the same as no setting, and the operator sees the app work.
        return None
    return value if value > 0 else None


def required_mb() -> int:
    return int(MEASURED_INFERENCE_PEAK_MB * SAFETY_FACTOR)


def live_inference_fits() -> bool:
    """True when this box has declared enough memory for one ensemble run.

    True whenever no budget is declared: the default is the behaviour the app
    has always had, and an operator who says nothing gets no new restriction.
    """
    budget = budget_mb()
    return budget is None or budget >= required_mb()


def why_not() -> str:
    """One sentence a visitor can act on. Empty when inference is available."""
    if live_inference_fits():
        return ""
    return (
        f"Live detection is off on this deployment: one run peaks at about "
        f"{MEASURED_INFERENCE_PEAK_MB} MB and this instance is sized at "
        f"{budget_mb()} MB, so running it would take the whole demo down. "
        f"The four bundled photos below were detected with the same ensemble and "
        f"the same settings, and their results are real."
    )
