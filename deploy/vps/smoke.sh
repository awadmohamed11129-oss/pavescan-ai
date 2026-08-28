#!/usr/bin/env bash
#
# PaveScan AI -- post-install smoke test. Run it on the server:
#
#   bash /opt/pavescan/app/deploy/vps/smoke.sh https://1-2-3-4.sslip.io
#
# With no argument it derives the sslip.io name from the server's own IP.
#
# Every check prints PASS or FAIL and the script exits non-zero if any failed,
# so it is usable as a gate rather than something to read and interpret. A
# deploy that has not passed this, and has not survived one real reboot, is not
# finished.

set -uo pipefail

APP_USER="${APP_USER:-pavescan}"
APP_HOME="${APP_HOME:-/opt/pavescan}"
APP_DIR="${APP_DIR:-${APP_HOME}/app}"
PORT="${PORT:-8501}"
SAMPLE="${SAMPLE:-${APP_DIR}/data/demo/samples/01_street_pothole.jpg}"

if [ $# -ge 1 ]; then
    URL="$1"
else
    SERVER_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{print $7; exit}')"
    URL="https://${SERVER_IP//./-}.sslip.io"
fi

FAILURES=0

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

as_app() {
    sudo -u "${APP_USER}" env HOME="${APP_HOME}" "$@"
}

printf '\nPaveScan smoke test against %s\n\n' "${URL}"

# --------------------------------------------------------------------------
printf 'Services\n'
# --------------------------------------------------------------------------

check "pavescan.service is active" "" systemctl is-active --quiet pavescan
check "caddy.service is active" "" systemctl is-active --quiet caddy
check "pavescan.service is enabled (starts at boot)" "" systemctl is-enabled --quiet pavescan
check "caddy.service is enabled (starts at boot)" "" systemctl is-enabled --quiet caddy

# --------------------------------------------------------------------------
printf '\nReachable over HTTPS\n'
# --------------------------------------------------------------------------
#
# Streamlit renders its content over a websocket after the first paint, so the
# root HTML is a bootstrap shell and grepping it for app text proves nothing.
# _stcore/health is the server's own readiness endpoint and is the honest check.

HEALTH="$(curl -fsS --max-time 30 "${URL}/_stcore/health" 2>/dev/null)"
check "HTTPS /_stcore/health says ok" "got '${HEALTH:-<no response>}'" \
    test "${HEALTH}" = "ok"

STATUS="$(curl -fsS --max-time 30 -o /dev/null -w '%{http_code}' "${URL}/" 2>/dev/null)"
check "HTTPS / returns 200" "got ${STATUS:-<no response>}" \
    test "${STATUS}" = "200"

# curl --fail already rejects an untrusted chain, so the two checks above
# passing over https:// is itself the proof that Caddy got a real certificate
# rather than falling back to its internal CA.
check "URL is https (certificate was trusted above)" "" \
    test "${URL#https://}" != "${URL}"

# --------------------------------------------------------------------------
printf '\nServing the build we think it is\n'
# --------------------------------------------------------------------------

LOCAL_REV="$(git -C "${APP_DIR}" rev-parse --short HEAD 2>/dev/null)"
git -C "${APP_DIR}" fetch --quiet origin master 2>/dev/null
REMOTE_REV="$(git -C "${APP_DIR}" rev-parse --short FETCH_HEAD 2>/dev/null)"
check "checkout matches origin/master" "local ${LOCAL_REV:-?}, origin ${REMOTE_REV:-?}" \
    test -n "${LOCAL_REV}" -a "${LOCAL_REV}" = "${REMOTE_REV}"

# --------------------------------------------------------------------------
printf '\nModel weights\n'
# --------------------------------------------------------------------------

MISSING="$(as_app "${APP_DIR}/.venv/bin/python" -c "
import sys
sys.path.insert(0, '${APP_DIR}')
from scripts.fetch_weights import list_missing_or_invalid
print(','.join(list_missing_or_invalid()))
" 2>/dev/null)"
check "all 5 weights present and sha256-valid" "${MISSING:-none missing}" \
    test -z "${MISSING}"

# --------------------------------------------------------------------------
printf '\nOne real inference -- the check a 1 GB box could never pass\n'
# --------------------------------------------------------------------------
#
# This is the whole reason for paying for a VPS. Loading the V4 ensemble plus
# the SegFormer road-gating session and pushing a full-size frame through it
# peaks near 1.96 GB (measured 2026-08-23, deploy/ORACLE-RUNBOOK.md section 0),
# which OOMs the free tier. If this passes, the app is not merely up: it works.
#
# The sample is a known positive. On the development machine the same call
# returns 6 detections in ~2.1 s, so a floor of 1 has real margin without
# pinning the test to a model version's exact output.

printf '  [....] running one V4 inference (slower on 2 shared vCPUs)\n'
INFER="$(as_app "${APP_DIR}/.venv/bin/python" - <<PY 2>/dev/null
import sys
sys.path.insert(0, "${APP_DIR}")
import cv2
from src.detection.model import load_ensemble_models, run_ensemble_inference

image = cv2.imread("${SAMPLE}")
if image is None:
    raise SystemExit("could not read ${SAMPLE}")
models, paths = load_ensemble_models("v4")
result = run_ensemble_inference(models, image, model_paths=paths, road_gating=True)
print(f'{len(result["detections"])} {result["inference_time_ms"]:.0f}')
PY
)"
INFER_COUNT="$(printf '%s' "${INFER}" | awk '{print $1}')"
INFER_MS="$(printf '%s' "${INFER}" | awk '{print $2}')"
check "V4 ensemble + road gating finds damage in a sample photo" \
    "${INFER_COUNT:-0} detections in ${INFER_MS:-?} ms" \
    test "${INFER_COUNT:-0}" -ge 1

# --------------------------------------------------------------------------

printf '\n'
if [ "${FAILURES}" -eq 0 ]; then
    printf 'All checks passed. %s is live.\n\n' "${URL}"
    exit 0
fi
printf '%d check(s) FAILED. Start with: journalctl -u pavescan -n 100 --no-pager\n\n' "${FAILURES}"
exit 1
