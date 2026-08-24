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
