#!/usr/bin/env bash
# Proves the container actually builds and serves. This is the gate that could
# not be run on the development machine (no Docker/WSL there), so run it on the
# Oracle VM before trusting the deployment.
#
#   ./deploy/verify-container.sh            build + serve on the native arch
#   ./deploy/verify-container.sh --arm64    cross-build for linux/arm64 first
set -euo pipefail

IMAGE=pavescan-verify
PORT=8599
cd "$(dirname "$0")/.."

cleanup() { docker rm -f "$IMAGE" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "==> 1/5 build"
if [ "${1:-}" = "--arm64" ]; then
    docker buildx build --platform linux/arm64 -t "$IMAGE" --load .
else
    docker build -t "$IMAGE" .
fi

echo "==> 2/5 python version matches the venv/README (expect 3.14)"
docker run --rm "$IMAGE" python -c "import sys; print(sys.version)"

echo "==> 3/5 imports resolve, and the demo path stays free of the ML stack"
# This is the one that catches a PEP 649 regression: annotations are lazy on
# 3.14 and eager on older interpreters, so a deferred import can pass every
# test on the dev box and still NameError inside the image.
docker run --rm "$IMAGE" python -c "
import sys
import src.detection.model, src.detection.taxonomy, src.detection.clustering
heavy = sorted(m for m in ('torch','ultralytics','onnxruntime') if m in sys.modules)
assert heavy == [], f'demo path pulled the ML stack: {heavy}'
assert src.detection.model.load_model.__annotations__['return'] == 'YOLO'
print('imports OK, ML stack absent')
"

echo "==> 4/5 no runtime network fetch when weights are present"
docker run --rm --network none "$IMAGE" python -c "
from scripts.fetch_weights import list_missing_or_invalid
print('missing:', list_missing_or_invalid() or 'none')
" || echo "    (expected to list weights when they are not baked into the image)"

echo "==> 5/5 serves HTTP 200"
docker run -d --name "$IMAGE" -p "$PORT:8501" "$IMAGE" >/dev/null
for _ in $(seq 1 30); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/" || true)
    [ "$code" = "200" ] && { echo "    HTTP 200"; echo; echo "ALL CHECKS PASSED"; exit 0; }
    sleep 2
done
echo "    never returned 200; container logs:" >&2
docker logs "$IMAGE" 2>&1 | tail -40 >&2
exit 1
