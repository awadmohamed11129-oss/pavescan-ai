"""Put the repo root on sys.path so `import src...` resolves.

pytest imports conftest.py before collecting anything, so this runs once for
the whole suite. It replaced the same four lines copy-pasted into 20 test
files.

It is not cosmetic. `python -m pytest` happens to work without it because
`-m` puts the working directory on sys.path; a bare `pytest` does not, and
the five newest test files never carried the boilerplate, so they depended on
being launched the one right way. CI can now use either.

There is no pyproject.toml or pytest.ini in this repo, so this is also the
only place a pytest setting can live.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
