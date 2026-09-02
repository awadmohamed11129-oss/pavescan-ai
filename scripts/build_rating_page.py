"""Build the phone rating page for the Lane V Phase 1 blind-rating test.

One self-contained HTML file: the pre-registered instructions, the pre-registered
1-5 scale, the 36 contact sheets, and a copy button that emits the one line
`scripts/analyze_blind_ratings.py --from-paste` expects. No login and no server:
every image is embedded as a data URI, because a published Artifact cannot reach
a local file or an outside host, and every rating stays in the browser.

The page makes exactly ONE outbound request, for the IBM Plex webfont from
Google Fonts. It degrades to the declared fallback stack offline, and nothing
about the rating depends on it -- but "no network" would be false, and a rater
on a metered phone deserves the true statement.

    VIRTUAL_ENV=...\\pavescan-ai\\.venv uv run --no-project python \\
        scripts/build_rating_page.py --out <path>.html

WHAT THIS SCRIPT IS NOT ALLOWED TO READ
---------------------------------------
`sheets_index.json` and the `web/` strips, and nothing else. `sheet_key.json`
holds the scan, the segment index, the chainage and PaveScan's PCI, and a page
built from it -- even with the fields unused -- would ship those numbers inside
the HTML for anyone who opened the source. The check at the end is not decorative:
it greps the generated markup for the key's own field names before writing.

The instructions and the scale are IMPORTED from the pre-registration rather than
retyped, so the human rater and the model rater cannot drift onto two different
rubrics.

DESIGN NOTES THAT ARE PROTOCOL, NOT TASTE
-----------------------------------------
* The 1-5 buttons are visually IDENTICAL. Colouring them green-to-red would tell
  the rater which end of the scale is bad before they looked at the road, and a
  severity ramp is exactly the anchoring the rubric avoids by carrying no PCI
  numbers.
* The strips sit on a fixed mid-grey plate in every theme. A white or black
  surround changes how much contrast the eye reads into a grey road surface, so
  the stimulus surround is deliberately invariant while the chrome around it
  follows the viewer's theme.
* Nothing on the page aggregates or scores the ratings. The rater sees what they
  entered and nothing derived from it.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.validation.blind_rating import (
    CANNOT_RATE,
    RATING_INSTRUCTIONS,
    RATING_SCALE,
    RUBRIC_VERSION,
)

BLIND_DIR = REPO_ROOT / "data" / "validation" / "blind_rating"
INDEX_PATH = BLIND_DIR / "sheets_index.json"
WEB_DIR = BLIND_DIR / "web"

# Field names that only exist in sheet_key.json. If any of these reaches the
# markup, the page is un-blinding itself.
FORBIDDEN_IN_MARKUP = (
    "pci",
    "segment_index",
    "start_m",
    "end_m",
    "scan_2026",
    "multi_clip",
    "n_defects",
    "frame_files",
)

CSS = """
:root {
  color-scheme: light;
  --ground: #eceae7;
  --panel: #f7f6f4;
  --line: #d3d0cb;
  --ink: #26282c;
  --ink-soft: #5d6169;
  --accent: #3f5f96;
  --accent-ink: #ffffff;
  --focus: #3f5f96;
  /* Fixed in every theme on purpose: the surround must not change how much
     contrast the eye reads into a grey road surface. */
  --plate: #6b6d70;
  --plate-line: #575a5d;
}
/* Plain, un-nested form on purpose: CSS nesting only reached Safari in 17.2 and
   this page is meant to be rated on a phone. A nested block that silently fails
   to parse would leave dark-theme viewers reading dark ink on a dark ground. */
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --ground: #17181b;
    --panel: #212327;
    --line: #34373c;
    --ink: #e7e6e3;
    --ink-soft: #9a9ea6;
    --accent: #8fb0e6;
    --accent-ink: #16181c;
    --focus: #8fb0e6;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --ground: #17181b;
  --panel: #212327;
  --line: #34373c;
  --ink: #e7e6e3;
  --ink-soft: #9a9ea6;
  --accent: #8fb0e6;
  --accent-ink: #16181c;
  --focus: #8fb0e6;
}

* { box-sizing: border-box; }

body {
  margin: 0;
  background: var(--ground);
  color: var(--ink);
  font-family: "IBM Plex Sans", ui-sans-serif, system-ui, sans-serif;
  font-size: 16px;
  line-height: 1.5;
  -webkit-text-size-adjust: 100%;
}

.mono {
  font-family: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
  font-variant-numeric: tabular-nums;
}

/* ---------- top bar ---------- */

header {
  position: sticky;
  top: 0;
  z-index: 10;
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 14px;
  background: var(--panel);
  border-bottom: 1px solid var(--line);
}
header h1 {
  margin: 0;
  font-size: 13px;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--ink-soft);
}
#counter {
  margin-left: auto;
  font-size: 14px;
  color: var(--ink-soft);
}
.linkbtn {
  border: 1px solid var(--line);
  background: none;
  color: var(--ink);
  font: inherit;
  font-size: 13px;
  padding: 5px 11px;
  border-radius: 3px;
  cursor: pointer;
}
.linkbtn:hover { border-color: var(--accent); }

#bar { height: 3px; background: var(--line); }
#bar > div {
  height: 100%;
  width: 0;
  background: var(--accent);
  transition: width 0.18s linear;
}

/* ---------- sheet ---------- */

main { padding: 0 0 200px; }

.sheet { display: flex; flex-direction: column; gap: 0; }
/* An author `display` beats the browser's own `[hidden]` rule, so without this
   line every sheet stays on screen and the rater sees the whole road at once. */
.sheet[hidden] { display: none; }
.sheet-id {
  padding: 12px 14px 8px;
  font-size: 13px;
  letter-spacing: 0.04em;
  color: var(--ink-soft);
}
.plate {
  background: var(--plate);
  padding: 8px;
  display: flex;
  flex-direction: column;
  gap: 8px;
}
.plate img {
  display: block;
  width: 100%;
  height: auto;
  border: 1px solid var(--plate-line);
}
.hint {
  padding: 14px;
  font-size: 14px;
  color: var(--ink-soft);
  max-width: 62ch;
}

/* ---------- rating bar ---------- */

#dock {
  position: fixed;
  left: 0;
  right: 0;
  bottom: 0;
  z-index: 10;
  background: var(--panel);
  border-top: 1px solid var(--line);
  padding: 10px 10px calc(10px + env(safe-area-inset-bottom));
  display: flex;
  flex-direction: column;
  gap: 8px;
}
#scale {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 6px;
}
/* Identical by design -- see the module docstring. No severity ramp. */
.rate {
  appearance: none;
  border: 1px solid var(--line);
  background: var(--ground);
  color: var(--ink);
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 19px;
  font-weight: 500;
  min-height: 52px;
  border-radius: 4px;
  cursor: pointer;
}
.rate[aria-pressed="true"] {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--accent-ink);
}
.nav { display: flex; gap: 6px; align-items: center; }
.nav button { flex: 1; }
.nav .linkbtn { min-height: 40px; }
#label {
  flex: 2;
  text-align: center;
  font-size: 13px;
  color: var(--ink-soft);
  min-height: 40px;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 0 4px;
}

:focus-visible { outline: 2px solid var(--focus); outline-offset: 2px; }

/* ---------- rubric + output ---------- */

dialog {
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--ink);
  border-radius: 6px;
  padding: 0;
  width: min(94vw, 62ch);
  max-height: 84vh;
}
dialog::backdrop { background: rgba(0, 0, 0, 0.55); }
.dlg-body { padding: 18px; overflow-y: auto; max-height: calc(84vh - 60px); }
.dlg-foot {
  padding: 10px 18px calc(14px + env(safe-area-inset-bottom));
  border-top: 1px solid var(--line);
  display: flex;
  justify-content: flex-end;
}
dialog h2 {
  margin: 0 0 10px;
  font-size: 15px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--ink-soft);
}
dialog p { margin: 0 0 12px; font-size: 15px; }
dl { margin: 0; display: grid; grid-template-columns: auto 1fr; gap: 8px 12px; }
dt {
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-weight: 600;
  color: var(--accent);
}
dd { margin: 0; font-size: 15px; }
textarea {
  width: 100%;
  min-height: 130px;
  background: var(--ground);
  color: var(--ink);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 10px;
  font-family: "IBM Plex Mono", ui-monospace, monospace;
  font-size: 12px;
  line-height: 1.6;
  resize: vertical;
}
#copystate { font-size: 13px; color: var(--ink-soft); margin-right: auto; }

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; }
}
"""


def data_uri(path: Path) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(path.read_bytes()).decode(
        "ascii"
    )


def build_html(sheets: list[dict], web_dir: Path | None = None) -> str:
    """Render the page. `web_dir` overrides WEB_DIR so tests can build against
    stand-in strips -- the real ones are git-ignored and absent on a fresh
    clone, which used to skip every check on this page including the blinding
    ones."""
    web = web_dir or WEB_DIR
    scale_rows = "\n".join(
        f"      <dt>{n}</dt><dd>{text}</dd>" for n, text in sorted(RATING_SCALE.items())
    )
    scale_rows += (
        f"\n      <dt>{CANNOT_RATE}</dt><dd>Cannot judge this stretch -- too dark, too "
        "blurred, blocked by a vehicle, or not road.</dd>"
    )
    instructions = "".join(
        f"      <p>{para.strip()}</p>\n"
        for para in RATING_INSTRUCTIONS.strip().split("\n\n")
    )

    sections = []
    for i, sheet in enumerate(sheets):
        imgs = "\n".join(
            f'        <img src="{data_uri(web / name)}" alt="road surface, '
            f'strip {k} of {len(sheet["strips"])}" loading="lazy" decoding="async">'
            for k, name in enumerate(sheet["strips"], start=1)
        )
        sections.append(
            f'    <section class="sheet" data-sheet="{sheet["sheet_id"]}"'
            f"{'' if i == 0 else ' hidden'}>\n"
            f'      <div class="sheet-id mono">{sheet["sheet_id"]}</div>\n'
            f'      <div class="plate">\n{imgs}\n      </div>\n'
            '      <p class="hint">Rate the driven lane only. Worst thing you can '
            "clearly see in the stretch, not the average.</p>\n"
            "    </section>"
        )

    buttons = "\n".join(
        f'        <button class="rate mono" data-value="{v}" aria-pressed="false" '
        f'aria-label="Rate {v}">{v}</button>'
        for v in [*sorted(RATING_SCALE), CANNOT_RATE]
    )

    ids = json.dumps([s["sheet_id"] for s in sheets])

    # The viewport meta is not decoration: without it a phone lays the page out
    # at 980 CSS px and scales it down, which shrinks the strips below the size
    # the rubric assumes and the buttons below a thumb. A published Artifact
    # wraps this file in its own head, so the doctype is a harmless duplicate
    # there (a DOCTYPE token in body is ignored) -- it is here so the file is
    # also correct opened straight off disk.
    return f"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind Pavement Rating</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}</style>

<header>
  <h1>Blind rating</h1>
  <button class="linkbtn" id="open-rubric" type="button">Scale</button>
  <button class="linkbtn" id="open-output" type="button">Output</button>
  <span id="counter" class="mono">1 / {len(sheets)}</span>
</header>
<div id="bar"><div></div></div>

<main id="sheets">
{chr(10).join(sections)}
</main>

<div id="dock">
  <div id="scale">
{buttons}
  </div>
  <div class="nav">
    <button class="linkbtn" id="prev" type="button">Back</button>
    <span id="label">Pick 1&ndash;5, or {CANNOT_RATE}</span>
    <button class="linkbtn" id="next" type="button">Skip</button>
  </div>
</div>

<dialog id="rubric">
  <div class="dlg-body">
    <h2>What to do</h2>
{instructions}    <h2>The scale</h2>
    <dl>
{scale_rows}
    </dl>
  </div>
  <div class="dlg-foot"><button class="linkbtn" id="close-rubric" type="button">Close</button></div>
</dialog>

<dialog id="output">
  <div class="dlg-body">
    <h2>Your ratings</h2>
    <p id="outstate"></p>
    <textarea id="outtext" readonly spellcheck="false"></textarea>
  </div>
  <div class="dlg-foot">
    <span id="copystate"></span>
    <button class="linkbtn" id="copy" type="button">Copy</button>
    <button class="linkbtn" id="close-output" type="button" style="margin-left:6px">Close</button>
  </div>
</dialog>

<script>
(function () {{
  "use strict";
  var RUBRIC = {json.dumps(RUBRIC_VERSION)};
  var IDS = {ids};
  var STORE = "blind-rating-" + RUBRIC;
  var sections = Array.prototype.slice.call(document.querySelectorAll(".sheet"));
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".rate"));
  var counter = document.getElementById("counter");
  var fill = document.querySelector("#bar > div");
  var label = document.getElementById("label");
  var at = 0;
  var answers = {{}};

  try {{
    answers = JSON.parse(localStorage.getItem(STORE) || "{{}}") || {{}};
  }} catch (e) {{
    answers = {{}};
  }}

  function save() {{
    try {{
      localStorage.setItem(STORE, JSON.stringify(answers));
    }} catch (e) {{
      /* private window, or storage blocked: the page still works, this run only */
    }}
  }}

  function rated() {{
    var n = 0;
    for (var i = 0; i < IDS.length; i++) {{
      if (answers[IDS[i]] !== undefined) n++;
    }}
    return n;
  }}

  function render() {{
    for (var i = 0; i < sections.length; i++) sections[i].hidden = i !== at;
    var id = IDS[at];
    var mine = answers[id];
    counter.textContent = (at + 1) + " / " + IDS.length;
    fill.style.width = (100 * rated() / IDS.length) + "%";
    for (var j = 0; j < buttons.length; j++) {{
      buttons[j].setAttribute(
        "aria-pressed", String(buttons[j].dataset.value === String(mine))
      );
    }}
    label.textContent = mine === undefined
      ? rated() + " of " + IDS.length + " rated"
      : "Rated " + mine + "  \\u00b7  " + rated() + " of " + IDS.length;
    document.getElementById("next").textContent =
      at === IDS.length - 1 ? "Done" : (mine === undefined ? "Skip" : "Next");
    window.scrollTo(0, 0);
  }}

  function go(i) {{
    at = Math.max(0, Math.min(IDS.length - 1, i));
    render();
  }}

  function nextUnrated() {{
    for (var i = at + 1; i < IDS.length; i++) {{
      if (answers[IDS[i]] === undefined) return i;
    }}
    return -1;
  }}

  function choose(value) {{
    answers[IDS[at]] = value;
    save();
    var n = nextUnrated();
    if (n === -1) {{
      render();
      if (rated() === IDS.length) showOutput();
    }} else {{
      go(n);
    }}
  }}

  buttons.forEach(function (b) {{
    b.addEventListener("click", function () {{
      var v = b.dataset.value;
      choose(v === {json.dumps(CANNOT_RATE)} ? v : parseInt(v, 10));
    }});
  }});
  document.getElementById("prev").addEventListener("click", function () {{ go(at - 1); }});
  document.getElementById("next").addEventListener("click", function () {{
    if (at === IDS.length - 1) showOutput(); else go(at + 1);
  }});

  document.addEventListener("keydown", function (e) {{
    if (e.target.tagName === "TEXTAREA") return;
    if (e.key >= "1" && e.key <= "5") choose(parseInt(e.key, 10));
    else if (e.key === "x" || e.key === "X") choose({json.dumps(CANNOT_RATE)});
    else if (e.key === "ArrowRight") go(at + 1);
    else if (e.key === "ArrowLeft") go(at - 1);
  }});

  function line() {{
    var parts = [RUBRIC];
    for (var i = 0; i < IDS.length; i++) {{
      if (answers[IDS[i]] !== undefined) parts.push(IDS[i] + "=" + answers[IDS[i]]);
    }}
    return parts.join(" ");
  }}

  var outDlg = document.getElementById("output");
  var rubricDlg = document.getElementById("rubric");

  function showOutput() {{
    var n = rated();
    document.getElementById("outtext").value = line();
    document.getElementById("outstate").textContent = n === IDS.length
      ? "All " + IDS.length + " rated. Send this line back."
      : n + " of " + IDS.length + " rated. The analysis needs all " + IDS.length
        + ", so finish the rest before sending.";
    document.getElementById("copystate").textContent = "";
    outDlg.showModal();
  }}

  document.getElementById("open-output").addEventListener("click", showOutput);
  document.getElementById("close-output").addEventListener("click", function () {{
    outDlg.close();
  }});
  document.getElementById("open-rubric").addEventListener("click", function () {{
    rubricDlg.showModal();
  }});
  document.getElementById("close-rubric").addEventListener("click", function () {{
    rubricDlg.close();
  }});

  document.getElementById("copy").addEventListener("click", function () {{
    var box = document.getElementById("outtext");
    var state = document.getElementById("copystate");
    function fallback() {{
      box.focus();
      box.select();
      var ok = false;
      try {{ ok = document.execCommand("copy"); }} catch (e) {{ ok = false; }}
      state.textContent = ok ? "Copied" : "Select the text above and copy it";
    }}
    if (navigator.clipboard && navigator.clipboard.writeText) {{
      navigator.clipboard.writeText(box.value).then(function () {{
        state.textContent = "Copied";
      }}, fallback);
    }} else {{
      fallback();
    }}
  }});

  var first = nextUnrated();
  go(answers[IDS[0]] === undefined ? 0 : (first === -1 ? 0 : first));
}})();
</script>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="where to write the .html")
    args = ap.parse_args()

    index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    if index["rubric_version"] != RUBRIC_VERSION:
        print(f"index is rubric {index['rubric_version']}, expected {RUBRIC_VERSION}")
        return 1
    sheets = index["sheets"]

    missing = [
        name for s in sheets for name in s["strips"] if not (WEB_DIR / name).exists()
    ]
    if missing:
        print(f"{len(missing)} strip image(s) missing from {WEB_DIR}: {missing[:3]}")
        return 1

    html = build_html(sheets)

    # The un-blinding check. Strip the base64 payloads first -- random base64
    # contains every short substring eventually, so scanning them would be noise.
    markup = re.sub(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", "", html).lower()
    leaks = [word for word in FORBIDDEN_IN_MARKUP if word in markup]
    if leaks:
        print(f"REFUSING TO WRITE: markup contains key-only field(s) {leaks}")
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    n_img = sum(len(s["strips"]) for s in sheets)
    print(
        f"{len(sheets)} sheets, {n_img} strips embedded\n"
        f"  rubric   {RUBRIC_VERSION} (instructions and scale imported, not retyped)\n"
        f"  blinding no key-only field name appears in the markup\n"
        f"  wrote    {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
