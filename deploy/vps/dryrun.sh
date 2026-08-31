#!/usr/bin/env bash
#
# PaveScan AI -- dry run for the VPS kit. Run it from a repo checkout on ANY
# machine, before there is a server:
#
#   bash deploy/vps/dryrun.sh          # SKIP_NETWORK=1 to stay offline
#
# It answers one question: would install.sh find everything it reaches for?
# Every repo path the kit references, every external URL it downloads from, and
# the places where two files have to agree with each other (the apt list vs
# packages.txt, the unit's ExecStart vs the venv install.sh builds).
#
# It cannot prove the install works -- only a real server does that -- but it
# catches the failure this kit is most likely to have, which is a path or an
# asset that moved since it was written.
#
# Note on carriage returns: this is meant to run on the Windows development
# machine too, where a checkout can carry CRLF and Python's print emits \r\n.
# Every value compared against a file's contents is stripped, or a perfectly
# good package name or URL fails for a reason that has nothing to do with the
# deploy.

set -uo pipefail

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${KIT_DIR}/../.." && pwd)"

FAILURES=0
SKIP_NETWORK="${SKIP_NETWORK:-0}"
CR=$'\r'

# check <description> <detail-or-empty> <command...>
# The command is run by check itself rather than before it, so no result has to
# survive in $? across an argument list.
check() {
    description="$1"
    detail="$2"
    shift 2
    if "$@" >/dev/null 2>&1; then
        printf '  [PASS] %s%s\n' "${description}" "${detail:+ -- ${detail}}"
    else
        printf '  [FAIL] %s%s\n' "${description}" "${detail:+ -- ${detail}}"
        FAILURES=$((FAILURES + 1))
    fi
}

printf '\nPaveScan VPS kit dry run\n  repo: %s\n\n' "${REPO_ROOT}"

# --------------------------------------------------------------------------
printf 'Kit files\n'
# --------------------------------------------------------------------------

for f in install.sh pavescan.service Caddyfile smoke.sh dryrun.sh README.md \
    requirements-cpu.txt; do
    check "deploy/vps/${f}" "" test -f "${KIT_DIR}/${f}"
done

# A shell script with CRLF endings dies on Linux with a confusing
# "bad interpreter: /usr/bin/env bash^M". Cheaper to catch here than on the box.
# deploy/vps/.gitattributes pins these to LF so a Windows checkout cannot
# reintroduce them; this check is what would notice if that pin were lost.
# Counting CR bytes rather than grepping for one: grep on a Windows dev box
# opens the file in text mode and strips CRLF before the pattern is applied, so
# `grep -q $'\r'` PASSES on a CRLF file -- on the one platform that introduces
# them, which made this check inert exactly where it was needed.
# shellcheck disable=SC2329  # invoked indirectly, as an argument to check()
has_unix_endings() {
    [ "$(tr -cd "${CR}" < "$1" | wc -c)" -eq 0 ]
}
for f in install.sh smoke.sh dryrun.sh pavescan.service Caddyfile requirements-cpu.txt; do
    check "deploy/vps/${f} has Unix line endings" "" \
        has_unix_endings "${KIT_DIR}/${f}"
done

# --------------------------------------------------------------------------
printf '\nRepo paths the kit reaches for\n'
# --------------------------------------------------------------------------

for p in \
    requirements.txt \
    packages.txt \
    app/dashboard.py \
    scripts/fetch_weights.py \
    .streamlit/config.toml \
    data/demo/samples/01_street_pothole.jpg
do
    check "${p}" "" test -e "${REPO_ROOT}/${p}"
done

# --------------------------------------------------------------------------
printf '\nPlaces two files have to agree\n'
# --------------------------------------------------------------------------

# The apt list in install.sh must stay identical to packages.txt, which is what
# Streamlit Cloud installs. If they drift, one environment gets a shared object
# the other does not and OpenCV or ffmpeg fails only in production.
MISSING_PKGS=""
while read -r pkg; do
    pkg="${pkg%"${CR}"}"
    [ -n "${pkg}" ] || continue
    if ! grep -qE "^[[:space:]]+${pkg} \\\\$" "${KIT_DIR}/install.sh"; then
        MISSING_PKGS="${MISSING_PKGS} ${pkg}"
    fi
done < "${REPO_ROOT}/packages.txt"
check "install.sh installs every package in packages.txt" "${MISSING_PKGS:-all present}" \
    test -z "${MISSING_PKGS}"

# install.sh rewrites ExecStart, but the shipped unit should already point at
# the venv install.sh builds, so the file reads correctly on its own and a
# manual `cp` of it is not a trap.
check "pavescan.service ExecStart matches the venv install.sh creates" "" \
    grep -q '^ExecStart=/opt/pavescan/app/.venv/bin/streamlit run app/dashboard.py' \
    "${KIT_DIR}/pavescan.service"

check "pavescan.service WorkingDirectory matches APP_DIR" "" \
    grep -q '^WorkingDirectory=/opt/pavescan/app$' "${KIT_DIR}/pavescan.service"

# The entry point is dashboard.py and never a page file -- launching a page file
# drops the sidebar. A PreToolUse hook enforces that locally; a server has no
# hook, so it is a grep here.
check "service launches dashboard.py, not a page file" "" \
    grep -q 'app/dashboard.py' "${KIT_DIR}/pavescan.service"

# Reboot survival is two lines, and both are easy to lose in an edit.
check "service restarts on failure" "" \
    grep -q '^Restart=always$' "${KIT_DIR}/pavescan.service"
check "service starts at boot" "" \
    grep -q '^WantedBy=multi-user.target$' "${KIT_DIR}/pavescan.service"

# Every placeholder in the Caddyfile must be one install.sh actually replaces,
# or a literal __DOMAIN__ lands in /etc/caddy/Caddyfile and Caddy refuses to
# start.
UNSUBBED=""
while read -r token; do
    token="${token%"${CR}"}"
    [ -n "${token}" ] || continue
    if ! grep -q -- "s|${token}|" "${KIT_DIR}/install.sh"; then
        UNSUBBED="${UNSUBBED} ${token}"
    fi
done < <(grep -oE '__[A-Z_]+__' "${KIT_DIR}/Caddyfile" | sort -u)
check "install.sh substitutes every Caddyfile placeholder" "${UNSUBBED:-none left}" \
    test -z "${UNSUBBED}"

# --------------------------------------------------------------------------
printf '\nPython and dependency pins\n'
# --------------------------------------------------------------------------

PYVER="$(grep -oE 'PYTHON_VERSION:-[0-9]+\.[0-9]+' "${KIT_DIR}/install.sh" | head -1 | cut -d- -f2)"
check "install.sh pins a Python version" "${PYVER:-none found}" test -n "${PYVER}"

# An unpinned requirement is a bare name with no version specifier, which is
# what turns a reproducible box into a lottery months later.
UNPINNED="$(grep -cE '^[a-zA-Z][a-zA-Z0-9_.-]*[[:space:]]*$' "${REPO_ROOT}/requirements.txt" 2>/dev/null || true)"
check "every requirement is pinned" "${UNPINNED:-0} unpinned line(s)" \
    test "${UNPINNED:-0}" -eq 0

# The VPS installs torch from PyTorch's CPU index before it installs
# requirements.txt, so the two torch pins have to name the same version. If they
# drift, the second pass reinstalls torch from PyPI and the box silently grows
# the ~3 GB CUDA build deploy/vps/requirements-cpu.txt exists to avoid.
TORCH_PYPI="$(grep -oE '^torch==[0-9][^[:space:]]*' "${REPO_ROOT}/requirements.txt" | tr -d "${CR}")"
TORCH_CPU="$(grep -oE '^torch==[0-9][^[:space:]]*' "${KIT_DIR}/requirements-cpu.txt" | tr -d "${CR}")"
check "requirements-cpu.txt torch pin matches requirements.txt" \
    "${TORCH_CPU:-missing} vs ${TORCH_PYPI:-missing}" \
    test -n "${TORCH_PYPI}" -a "${TORCH_CPU}" = "${TORCH_PYPI}"

if [ "${SKIP_NETWORK}" != "1" ] && command -v uv >/dev/null 2>&1 && [ -n "${PYVER}" ]; then
    check "uv can provide Python ${PYVER}" "" \
        sh -c "uv python list --all-versions 2>/dev/null | grep -q cpython-${PYVER}"
else
    printf '  [skip] uv not on PATH, or SKIP_NETWORK=1\n'
fi

# --------------------------------------------------------------------------
printf '\nExternal downloads\n'
# --------------------------------------------------------------------------

if [ "${SKIP_NETWORK}" = "1" ]; then
    printf '  [skip] SKIP_NETWORK=1\n'
else
    check "uv installer reachable" "" \
        curl -fsSL --max-time 25 -o /dev/null 'https://astral.sh/uv/install.sh'
    check "PyTorch CPU index reachable" "" \
        curl -fsSL --max-time 25 -o /dev/null 'https://download.pytorch.org/whl/cpu/torch/'
    check "Caddy signing key reachable" "" \
        curl -fsSL --max-time 25 -o /dev/null 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key'
    check "Caddy apt repo definition reachable" "" \
        curl -fsSL --max-time 25 -o /dev/null 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt'

    # All five weights, including roadseg_segformer_b2.onnx. An earlier note
    # claimed the SegFormer ONNX was not attached to the release and that the
    # kit would need an scp from the development machine. This check is what
    # disproved that, so it is worth keeping rather than assuming either way.
    # `uv run --no-project python`, not bare `python`: on a default Git Bash
    # the latter is the Windows Store stub, which exits 49 and makes this
    # report "could not read the weights manifest" for a reason that has
    # nothing to do with the weights.
    WEIGHT_URLS="$(cd "${REPO_ROOT}" && uv run --no-project python -c "
from scripts.fetch_weights import EXPECTED_WEIGHTS, WEIGHTS_BASE_URL
for name in EXPECTED_WEIGHTS:
    print(f'{WEIGHTS_BASE_URL}/{name}')
" 2>/dev/null | tr -d '\r')"
    if [ -z "${WEIGHT_URLS}" ]; then
        check "could read the weights manifest" "uv run python could not import scripts.fetch_weights" false
    else
        for url in ${WEIGHT_URLS}; do
            check "release asset $(basename "${url}")" "" \
                curl -fsIL --max-time 25 -o /dev/null "${url}"
        done
    fi
fi

# --------------------------------------------------------------------------

printf '\n'
if [ "${FAILURES}" -eq 0 ]; then
    printf 'Dry run clean. Every path and asset the kit needs resolves.\n\n'
    exit 0
fi
printf '%d check(s) FAILED -- fix these before running install.sh on a server.\n\n' "${FAILURES}"
exit 1
