"""Smoke test — V3 landing pad for the retrained RDD2022 detector (headless).

Verifies the drop-in wiring built ahead of the Kaggle model landing:
1. MODEL_VERSIONS has a v3 slot pointing at the reserved pavescan_rdd2022_v2.pt.
2. load_ensemble_models("v3") fails loud + helpful while the file is absent,
   and loads both slots once it exists (test adapts to either state).
3. "auto" = Best of Both (V4) when the new detector is installed, V2 otherwise.
4. The "New Detector (RDD2022 v2)" preset selects v3; Balanced keeps "auto".
5. Detection page UI: Ensemble Version selectbox exists, the preset drives it,
   and a missing v3 file surfaces st.error — not a crash.

Run: python scripts/smoke_test_landing_pad.py   (exit 0 = pass)
"""

import sys
import types
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from streamlit.testing.v1 import AppTest

from src.detection.model import MODEL_VERSIONS, MODELS_DIR, load_ensemble_models
from src.detection.presets import DEFAULT_PRESET, DETECTION_PRESETS

PAGE = str(project_root / "app" / "pages" / "2_Detection.py")
NEW_DET = MODELS_DIR / "pavescan_rdd2022_v2.pt"

failures = []


def check(condition: bool, message: str) -> None:
    status = "ok " if condition else "FAIL"
    print(f"  [{status}] {message}")
    if not condition:
        failures.append(message)


print("== v3 slot wiring ==")
check("v3" in MODEL_VERSIONS, "MODEL_VERSIONS has a v3 entry")
check(
    MODEL_VERSIONS["v3"]
    == {"seg": "pavescan_crack_seg_v2.pt", "det": "pavescan_rdd2022_v2.pt"},
    "v3 = V2 seg + reserved pavescan_rdd2022_v2.pt",
)

print(f"== load_ensemble_models('v3') — new det file present: {NEW_DET.exists()} ==")
if NEW_DET.exists():
    models, paths = load_ensemble_models(version="v3")
    check(
        set(models) == {"pavescan_crack_seg_v2", "pavescan_rdd2022_v2"},
        f"v3 loads both slots ({sorted(models)})",
    )
else:
    try:
        load_ensemble_models(version="v3")
        check(False, "v3 with missing file should raise FileNotFoundError")
    except FileNotFoundError as e:
        check("pavescan_rdd2022_v2.pt" in str(e), f"raise names the missing file ({e})")

print("== 'auto' = Best of Both (V4) with graceful fallback ==")
models, _ = load_ensemble_models(version="auto")
check("pavescan_rdd2022" in models, "auto keeps the V1 detector")
if NEW_DET.exists():
    check(
        "pavescan_rdd2022_v2" in models,
        "auto includes the new detector when installed",
    )
    check(len(models) == 3, f"auto runs all three models ({sorted(models)})")
else:
    check(
        "pavescan_rdd2022_v2" not in models,
        "auto skips the new detector when missing (V2 behavior)",
    )

print("== v4 'Best of Both' slot wiring ==")
check("v4" in MODEL_VERSIONS, "MODEL_VERSIONS has a v4 entry")
check(
    MODEL_VERSIONS["v4"]
    == {
        "seg": "pavescan_crack_seg_v2.pt",
        "det": "pavescan_rdd2022.pt",
        "det2": "pavescan_rdd2022_v2.pt",
    },
    "v4 = V2 seg + BOTH detectors",
)
if NEW_DET.exists():
    models, _ = load_ensemble_models(version="v4")
    check(
        set(models)
        == {"pavescan_crack_seg_v2", "pavescan_rdd2022", "pavescan_rdd2022_v2"},
        f"v4 loads all three slots ({sorted(models)})",
    )
else:
    try:
        load_ensemble_models(version="v4")
        check(False, "v4 with missing file should raise FileNotFoundError")
    except FileNotFoundError as e:
        check("pavescan_rdd2022_v2.pt" in str(e), f"raise names the missing file ({e})")

print("== preset definitions ==")
check(
    DETECTION_PRESETS[DEFAULT_PRESET]["values"]["ensemble_version"] == "auto",
    "Balanced keeps ensemble_version 'auto' (default unchanged)",
)
new_preset = DETECTION_PRESETS.get("New Detector (RDD2022 v2)")
check(new_preset is not None, "New Detector preset exists")
check(
    new_preset is not None and new_preset["values"]["ensemble_version"] == "v3",
    "New Detector preset selects v3",
)
bob_preset = DETECTION_PRESETS.get("Best of Both (V2 + V3)")
check(bob_preset is not None, "Best of Both preset exists")
check(
    bob_preset is not None and bob_preset["values"]["ensemble_version"] == "v4",
    "Best of Both preset selects v4",
)

print("== Detection page UI (AppTest) ==")
at = AppTest.from_file(PAGE, default_timeout=120)
at.session_state["uploaded_files"] = [types.SimpleNamespace(name="fake.png")]
at.run()
check(not at.exception, f"initial run clean ({[e.value for e in at.exception]})")

at.sidebar.radio(key="detection_mode").set_value("Ensemble (Both Models)")
at.run()
check(not at.exception, "ensemble mode selected")
version_boxes = [w for w in at.sidebar.selectbox if w.key == "ensemble_version"]
check(len(version_boxes) == 1, "Ensemble Version selectbox rendered")
check(version_boxes[0].value == "auto", "ensemble version defaults to auto")

at.sidebar.selectbox(key="detection_preset").select("New Detector (RDD2022 v2)")
at.run()
check(not at.exception, "New Detector preset selected without exception")
check(
    at.session_state["ensemble_version"] == "v3",
    "preset drove ensemble_version to v3",
)

at.sidebar.selectbox(key="detection_preset").select("Best of Both (V2 + V3)")
at.run()
check(not at.exception, "Best of Both preset selected without exception")
check(
    at.session_state["ensemble_version"] == "v4",
    "preset drove ensemble_version to v4",
)
if not NEW_DET.exists():
    errors = " | ".join(e.value for e in at.error)
    check(
        "pavescan_rdd2022_v2.pt" in errors,
        f"missing v3 file surfaces st.error, not a crash ({errors[:120]})",
    )

print()
if failures:
    print(f"SMOKE TEST FAILED — {len(failures)} failure(s)")
    sys.exit(1)
print("SMOKE TEST PASSED — V3 landing pad wiring correct")
