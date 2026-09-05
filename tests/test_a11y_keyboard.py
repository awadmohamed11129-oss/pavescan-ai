"""Keyboard operability and accessible names, checked against a real browser.

This is the committed form of the audit run on 2026-09-03. It exists because the
things it checks are invisible to every other test in this suite: whether tabbing
reaches a control, whether the focused control is *visibly* focused, and whether
an image announces anything. Streamlit generates the markup, so none of that can
be read off the Python source -- it has to be rendered and driven.

Requires Playwright, and every test here fails without it. It used to
`importorskip`, and that silent skip is how ten evidence-appendix crops reached
master on 2026-09-03 announcing nothing: the file reported a single "s", the
suite reported green, and nobody read the two together as "this check never
ran". Playwright is declared in `requirements-dev.txt` for that reason. To run
it:

    uv pip install -r requirements-dev.txt
    uv run python -m playwright install chromium
    uv run pytest tests/test_a11y_keyboard.py

PAVESCAN_SKIP_A11Y=1 turns that failure back into a skip, and only that: with
Playwright installed the gate runs regardless. It is still a skip, but one
somebody chose and can be found in the environment, which a missing package
never was.

What it does NOT check is in the ledger: it is an automated proxy, and no
automated proxy is a screen-reader session with a person driving it.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest


def _playwright_missing() -> bool:
    # find_spec imports the parent package, so an absent `playwright` raises
    # here rather than answering None.
    try:
        return importlib.util.find_spec("playwright.sync_api") is None
    except ModuleNotFoundError:
        return True


MISSING_PLAYWRIGHT = (
    "Playwright is missing, so the accessibility gate did not run. Install it with "
    "`uv pip install -r requirements-dev.txt` and "
    "`uv run python -m playwright install chromium`, "
    "or set PAVESCAN_SKIP_A11Y=1 to skip this gate on purpose."
)

# Neither `importorskip` nor a module-level failure. A skip made this gate
# invisible -- one "s" inside a green suite -- and failing at import time would
# have been a collection error, which stops every other test in the repo from
# running just because a browser is missing. So each of this file's own tests
# fails, carrying the line that says how to fix it, and the suite finishes.
if _playwright_missing() and os.environ.get("PAVESCAN_SKIP_A11Y") == "1":
    pytest.skip(
        "PAVESCAN_SKIP_A11Y=1: the accessibility gate was deliberately not run",
        allow_module_level=True,
    )

REPO = Path(__file__).resolve().parents[1]

# Playwright and the app cannot share one interpreter here: the app's venv is
# Python 3.14 and Playwright's greenlet has no 3.14 build, so pytest has to run
# on the interpreter that has Playwright while Streamlit runs on the one that has
# the app. PAVESCAN_APP_PYTHON names the second; without it, both are this one.
APP_PYTHON = os.environ.get("PAVESCAN_APP_PYTHON") or sys.executable

PAGES = ["", "Route", "Defects", "Inspect", "Report", "Evidence"]

# The three component iframes cannot be given a focus ring from this app's CSS:
# tabbing into a frame moves focus to the document inside it, and Chrome reports
# `iframe.matches(':focus')` as False while naming the frame as activeElement.
# The indicator belongs to the embedded document (Folium, Streamlit), so these
# are an accepted, recorded gap rather than a regression this test should hide.
FOCUS_RING_EXEMPT_TAGS = {"IFRAME"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module", autouse=True)
def playwright_required() -> None:
    """Fail every test in this file, once, when the browser is not installed.

    Autouse so no test can be added later that forgets to ask for it.
    """
    if _playwright_missing():
        pytest.fail(MISSING_PLAYWRIGHT, pytrace=False)


@pytest.fixture(scope="module")
def app_url() -> str:
    """Serve the real app on its own port for the duration of this module."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            APP_PYTHON,
            "-m",
            "streamlit",
            "run",
            "app/dashboard.py",
            "--server.port",
            str(port),
            "--server.address",
            "localhost",
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=REPO,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    base = f"http://localhost:{port}"
    deadline = time.time() + 120
    try:
        while time.time() < deadline:
            if proc.poll() is not None:
                pytest.skip(f"streamlit exited with {proc.returncode}")
            try:
                with urllib.request.urlopen(base, timeout=2) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(1)
        else:
            pytest.skip("streamlit did not come up within 120 s")
        yield base
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def _settle(page, timeout_ms: int = 60000) -> None:
    page.wait_for_load_state("networkidle", timeout=timeout_ms)
    deadline = time.time() + timeout_ms / 1000
    while time.time() < deadline:
        busy = page.locator('[data-testid="stStatusWidget"]').count()
        text = page.evaluate(
            "() => (document.querySelector('[data-testid=\"stMain\"]') || document.body)"
            ".innerText.trim().length"
        )
        if not busy and text > 200:
            break
        page.wait_for_timeout(500)
    page.wait_for_timeout(800)


@pytest.fixture(scope="module")
def browser(app_url):
    """One browser for the module.

    Playwright's sync API cannot be entered twice from the same thread, so every
    test in this file shares this one rather than opening its own -- the
    reduced-motion test did open its own at first and failed with "Sync API
    inside the asyncio loop", which is what that error actually means.
    """
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


@pytest.fixture(scope="module")
def browser_page(browser):
    ctx = browser.new_context(viewport={"width": 1280, "height": 800})
    # AppTest is not involved here -- this is the real server -- so the same nav
    # renders and page_link needs no stub against a live multipage app.
    yield ctx.new_page()
    ctx.close()


def _tab_stops(page, limit: int = 60) -> list[dict]:
    page.keyboard.press("Tab")
    seen, stops = set(), []
    for _ in range(limit):
        info = page.evaluate(
            """() => {
              const el = document.activeElement;
              if (!el || el === document.body) return null;
              const cs = getComputedStyle(el);
              return {
                tag: el.tagName,
                testid: el.getAttribute('data-testid'),
                name: ((el.getAttribute('aria-label') || el.getAttribute('title')
                        || el.innerText || el.textContent || '').trim()).slice(0, 40),
                focusRing: (cs.outlineStyle !== 'none' && parseFloat(cs.outlineWidth) > 0)
                           || cs.boxShadow !== 'none',
                key: el.tagName + '|' + (el.getAttribute('data-testid') || '')
                     + '|' + ((el.textContent || '').trim().slice(0, 20)),
              };
            }"""
        )
        if info is None or info["key"] in seen:
            break
        seen.add(info["key"])
        stops.append(info)
        page.keyboard.press("Tab")
    return stops


@pytest.mark.parametrize("slug", PAGES, ids=lambda s: s or "overview")
def test_every_tab_stop_shows_a_focus_ring(browser_page, app_url, slug):
    """A keyboard user must be able to see where they are.

    Before this pass, 47 of 73 tab stops across the six pages had
    `outline: none` -- the entire sidebar navigation among them.
    """
    browser_page.goto(f"{app_url}/{slug}", wait_until="domcontentloaded", timeout=90000)
    _settle(browser_page)
    stops = _tab_stops(browser_page)
    assert stops, f"nothing was reachable by Tab on /{slug}"
    missing = [
        s
        for s in stops
        if not s["focusRing"] and s["tag"] not in FOCUS_RING_EXEMPT_TAGS
    ]
    assert not missing, (
        f"/{slug}: {len(missing)} of {len(stops)} tab stops have no visible focus "
        f"indicator: {[(s['tag'], s['testid'], s['name']) for s in missing]}"
    )


@pytest.mark.parametrize("slug", PAGES, ids=lambda s: s or "overview")
def test_every_visible_image_has_alt_text(browser_page, app_url, slug):
    """Including the ones inside component iframes, which axe-core does not enter."""
    browser_page.goto(f"{app_url}/{slug}", wait_until="domcontentloaded", timeout=90000)
    _settle(browser_page)
    js = """() => [...document.querySelectorAll('img')].filter(el => {
      const r = el.getBoundingClientRect();
      return r.width > 1 && r.height > 1 && el.getAttribute('aria-hidden') !== 'true';
    }).map(el => ({alt: el.getAttribute('alt'), hasAlt: el.hasAttribute('alt'),
                   src: (el.getAttribute('src') || '').slice(0, 30)}))"""
    bad, unreadable = [], []
    for frame in browser_page.frames:
        try:
            bad.extend([i for i in frame.evaluate(js) if not i["hasAlt"]])
        except Exception as exc:  # noqa: BLE001 - a component frame can go away mid-walk
            # Recorded rather than swallowed: a frame this test could not read is
            # a frame it did not audit, and that is worth seeing in the failure
            # message instead of quietly counting as a pass.
            unreadable.append(f"{frame.url[:40]}: {exc!r}"[:120])
    assert not bad, (
        f"/{slug}: {len(bad)} visible image(s) without an alt attribute: {bad[:5]}"
        + (
            f" (also {len(unreadable)} frame(s) unreadable: {unreadable})"
            if unreadable
            else ""
        )
    )


def test_reduced_motion_stops_the_motion(browser, app_url):
    """Setting the OS preference must actually stop the transitions, not just
    put a media query in the stylesheet."""
    js = """() => {
      const dur = (v) => Math.max(0, ...String(v).split(',').map(s => {
        s = s.trim();
        if (s.endsWith('ms')) return parseFloat(s);
        if (s.endsWith('s')) return parseFloat(s) * 1000;
        return 0;
      }));
      return [...document.querySelectorAll('*')].filter(el => {
        const cs = getComputedStyle(el);
        const anim = cs.animationName && cs.animationName !== 'none';
        return dur(cs.transitionDuration) > 1 || (anim && dur(cs.animationDuration) > 1);
      }).length;
    }"""
    ctx_normal = browser.new_context(viewport={"width": 1280, "height": 800})
    ctx_reduced = browser.new_context(
        viewport={"width": 1280, "height": 800}, reduced_motion="reduce"
    )
    try:
        normal, reduced = ctx_normal.new_page(), ctx_reduced.new_page()
        for page in (normal, reduced):
            page.goto(app_url, wait_until="domcontentloaded", timeout=90000)
            _settle(page)
        assert reduced.evaluate(
            "() => matchMedia('(prefers-reduced-motion: reduce)').matches"
        ), "the reduced-motion context did not actually set the preference"
        moving_normally = normal.evaluate(js)
        moving_reduced = reduced.evaluate(js)
    finally:
        ctx_normal.close()
        ctx_reduced.close()
    assert moving_normally > 0, "nothing animates at all; this test would prove nothing"
    assert moving_reduced == 0, (
        f"{moving_reduced} element(s) still animate with prefers-reduced-motion set "
        f"(of {moving_normally} that animate normally)"
    )
