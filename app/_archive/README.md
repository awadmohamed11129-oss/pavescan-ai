# Archived pages

Streamlit builds its automatic navigation from every `.py` file in `app/pages/`.
A leading underscore does **not** hide a page — `script_runner._mpa_v1` filters
only dot-prefixed files and `__init__.py` — so `_5_Mission.py` was rendering in
the sidebar as "5 Mission" despite the README claiming twice that it was hidden.

`_5_Mission.py` is a working drone flight planner from the project's original
drone-capture design, which was shelved in favour of dashcam capture. It is kept
here because it still runs and the history is real, not because it is part of
the product. Moving it out of `app/pages/` is what actually hides it.

To bring it back, move it into `app/pages/` and add an entry to `app/nav.py`.

## Round 8, 2026-09-02 — the visual-first redesign

Four pages moved here when the app was rebuilt around one owning visual per
screen instead of stat tiles and threshold sliders. All four still run; they are
kept because the code and the history are real, not because they are part of the
product. Nothing here is in `app/nav.py`.

- `_1_Upload.py` — the photo upload page. Its job is now the first tab of
  `app/pages/3_Inspect.py`, which leads with the result instead of the file
  picker.
- `_2_Detection.py` — the 1,212-line detection console: model pickers,
  confidence sliders, per-class tables, the compare-versions harness. The four
  pipeline stages it visualised are now the hero of `app/pages/2_Defects.py`;
  the controls it exposed are settings, and settings are not a page.
- `_3_Map.py` — replaced by `app/pages/1_Route.py`, which gives the map the
  viewport instead of putting four metric tiles above it.
- `_5_Scans.py` — the dashcam scan manager. Its gallery became the filmstrip on
  `app/pages/2_Defects.py`; its upload and job-progress half became the second
  tab of `app/pages/3_Inspect.py`.
