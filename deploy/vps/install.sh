#!/usr/bin/env bash
#
# PaveScan AI -- one-shot install on a fresh Ubuntu 24.04 VPS.
#
# Target: Hetzner CX22 (2 vCPU, 4 GB, x86_64). No Docker: plain apt + uv +
# systemd + Caddy, because the development machine has no container runtime to
# build or test an image with, so a Dockerfile here would ship unverified.
#
# Run as root on the server:
#
#   git clone https://github.com/awadmohamed11129-oss/pavescan-ai.git /opt/pavescan/app
#   bash /opt/pavescan/app/deploy/vps/install.sh
#
# Idempotent: re-running upgrades the checkout, re-syncs dependencies and
# restarts the service. It does not destroy data/scans.
#
# Every step prints what it is about to do, and the script stops on the first
# failure rather than leaving a half-built box.

set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/awadmohamed11129-oss/pavescan-ai.git}"
REPO_REF="${REPO_REF:-master}"
APP_USER="${APP_USER:-pavescan}"
APP_HOME="${APP_HOME:-/opt/pavescan}"
APP_DIR="${APP_DIR:-${APP_HOME}/app}"
PORT="${PORT:-8501}"
SWAP_SIZE="${SWAP_SIZE:-2G}"
PYTHON_VERSION="${PYTHON_VERSION:-3.14}"

KIT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

say() { printf '\n=== %s\n' "$*"; }
die() { printf '\nERROR: %s\n' "$*" >&2; exit 1; }

# --------------------------------------------------------------------------
# 0. Preconditions
# --------------------------------------------------------------------------

[ "$(id -u)" -eq 0 ] || die "run this as root (sudo bash $0)"

if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    [ "${ID:-}" = "ubuntu" ] || say "WARNING: expected Ubuntu, found '${ID:-unknown}'"
    case "${VERSION_ID:-}" in
        24.04) : ;;
        *) say "WARNING: tuned for Ubuntu 24.04, found '${VERSION_ID:-unknown}'" ;;
    esac
fi

# The public IP is read from the interface rather than an echo service, so the
# install still works on a box with no outbound path to one. Hetzner assigns
# the public address directly to the NIC, with no NAT in front of it.
# $7 only lands on the address when the route has a gateway
# ("1.1.1.1 via GW dev eth0 src ADDR"); on a directly attached route the
# "via GW" pair is absent and $7 is the uid, or nothing at all. Read the
# field after "src" instead, which is there either way.
SERVER_IP="${SERVER_IP:-$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for (i = 1; i < NF; i++) if ($i == "src") {print $(i + 1); exit}}')}"
[ -n "${SERVER_IP}" ] || die "could not determine this server's IPv4 address; set SERVER_IP=..."

# sslip.io resolves 1-2-3-4.sslip.io to 1.2.3.4, so HTTPS works with no domain
# to buy and no DNS to configure. Override DOMAIN once a real name exists.
DOMAIN="${DOMAIN:-${SERVER_IP//./-}.sslip.io}"

say "Installing PaveScan on ${SERVER_IP} as https://${DOMAIN}"

# --------------------------------------------------------------------------
# 1. System packages
# --------------------------------------------------------------------------

say "Installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
# Keep this list identical to the repo's packages.txt (deploy/vps/dryrun.sh
# fails if they drift):
#   ffmpeg           - src/video/gps.py and sampling.py shell out to ffmpeg/ffprobe
#   libgl1, libglib2 - OpenCV's shared objects
apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0t64 \
    ca-certificates \
    curl \
    git \
    debian-keyring \
    debian-archive-keyring \
    apt-transport-https

# --------------------------------------------------------------------------
# 2. Caddy (HTTPS with automatic certificates)
# --------------------------------------------------------------------------

if ! command -v caddy >/dev/null 2>&1; then
    say "Installing Caddy from the official repository"
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' \
        | gpg --batch --yes --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' \
        > /etc/apt/sources.list.d/caddy-stable.list
    apt-get update -qq
    apt-get install -y caddy
else
    say "Caddy already installed"
fi

# --------------------------------------------------------------------------
# 3. Swap -- insurance, not a substitute for RAM
# --------------------------------------------------------------------------
#
# One 2560x1440 inference pass peaks at ~1.96 GB (measured 2026-08-23, see
# deploy/ORACLE-RUNBOOK.md section 0). That fits 4 GB with room, but two
# concurrent visitors would not, and an OOM kill mid-request is the worst
# failure mode for the one thing recruiters look at.

if [ "$(swapon --show --noheadings | wc -l)" -eq 0 ]; then
    say "Creating a ${SWAP_SIZE} swap file"
    fallocate -l "${SWAP_SIZE}" /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
    chmod 600 /swapfile
    mkswap /swapfile >/dev/null
    swapon /swapfile
    grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
else
    say "Swap already present, leaving it alone"
fi

# --------------------------------------------------------------------------
# 4. Application user and checkout
# --------------------------------------------------------------------------

if ! id -u "${APP_USER}" >/dev/null 2>&1; then
    say "Creating system user ${APP_USER}"
    useradd --system --create-home --home-dir "${APP_HOME}" --shell /usr/sbin/nologin "${APP_USER}"
else
    say "User ${APP_USER} already exists"
fi
mkdir -p "${APP_HOME}"

# The clone below runs as root and the tree is then chowned to ${APP_USER}, so
# every later root-run `git -C "${APP_DIR}"` -- here on a re-run, and in
# smoke.sh -- meets a repository it does not own. Git 2.35.2 and newer refuse
# that outright ("dubious ownership"), which made smoke.sh's checkout check
# FAIL and killed a second install.sh under `set -e`.
git config --system --add safe.directory "${APP_DIR}" 2>/dev/null || true

if [ -d "${APP_DIR}/.git" ]; then
    say "Updating the existing checkout to ${REPO_REF}"
    git -C "${APP_DIR}" fetch --depth 1 origin "${REPO_REF}"
    git -C "${APP_DIR}" checkout -f FETCH_HEAD
else
    say "Cloning ${REPO_URL} (${REPO_REF})"
    git clone --depth 1 --branch "${REPO_REF}" "${REPO_URL}" "${APP_DIR}"
fi

# Scan results and downloaded weights must outlive a redeploy.
mkdir -p "${APP_DIR}/data/scans" "${APP_DIR}/models"
chown -R "${APP_USER}:${APP_USER}" "${APP_HOME}"

# --------------------------------------------------------------------------
# 5. Python via uv
# --------------------------------------------------------------------------

if ! command -v uv >/dev/null 2>&1; then
    say "Installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/usr/local/bin sh
fi

say "Building the virtualenv on Python ${PYTHON_VERSION}"
# Ubuntu 24.04 ships Python 3.12; the pins (torch 2.11.0, onnxruntime 1.28.0)
# are the cp314 wheels the dev venv uses, so uv fetches a managed 3.14.
sudo -u "${APP_USER}" env HOME="${APP_HOME}" \
    uv venv --python "${PYTHON_VERSION}" "${APP_DIR}/.venv"
# CPU torch first, from PyTorch's index -- deploy/vps/requirements-cpu.txt says
# why. --index-url makes that the primary index so torch and torchvision come
# from there; --extra-index-url keeps PyPI available for everything those
# wheels depend on, which that index does not host.
say "Installing CPU-only torch (the PyPI wheel on Linux is the CUDA build)"
sudo -u "${APP_USER}" env HOME="${APP_HOME}" \
    uv pip install --python "${APP_DIR}/.venv/bin/python" \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple \
        -r "${APP_DIR}/deploy/vps/requirements-cpu.txt"

say "Installing the rest of the requirements"
sudo -u "${APP_USER}" env HOME="${APP_HOME}" \
    uv pip install --python "${APP_DIR}/.venv/bin/python" -r "${APP_DIR}/requirements.txt"

# --------------------------------------------------------------------------
# 6. Model weights
# --------------------------------------------------------------------------
#
# ~232 MB across five files, none of them in git. All five -- including
# roadseg_segformer_b2.onnx, which earlier notes claimed was missing -- are
# attached to the weights-v1.0 GitHub release, so this needs no scp from a
# developer machine. scripts/fetch_weights.py verifies every sha256 and deletes
# anything that fails, so a truncated download cannot be served.

say "Fetching model weights (~232 MB, verified by sha256)"
sudo -u "${APP_USER}" env HOME="${APP_HOME}" \
    "${APP_DIR}/.venv/bin/python" "${APP_DIR}/scripts/fetch_weights.py"

# --------------------------------------------------------------------------
# 7. systemd
# --------------------------------------------------------------------------

say "Installing the pavescan service"
sed \
    -e "s|^User=.*|User=${APP_USER}|" \
    -e "s|^Group=.*|Group=${APP_USER}|" \
    -e "s|^WorkingDirectory=.*|WorkingDirectory=${APP_DIR}|" \
    -e "s|^Environment=HOME=.*|Environment=HOME=${APP_HOME}|" \
    -e "s|^ExecStart=.*|ExecStart=${APP_DIR}/.venv/bin/streamlit run app/dashboard.py --server.port=${PORT} --server.address=127.0.0.1|" \
    "${KIT_DIR}/pavescan.service" > /etc/systemd/system/pavescan.service

systemctl daemon-reload
systemctl enable pavescan
systemctl restart pavescan

# --------------------------------------------------------------------------
# 8. Caddy configuration
# --------------------------------------------------------------------------

say "Configuring Caddy for ${DOMAIN}"
sed \
    -e "s|__DOMAIN__|${DOMAIN}|g" \
    -e "s|__PORT__|${PORT}|g" \
    "${KIT_DIR}/Caddyfile" > /etc/caddy/Caddyfile

systemctl enable caddy
systemctl restart caddy

# ufw is inactive on a stock Hetzner image; only touch it if someone turned it on.
if command -v ufw >/dev/null 2>&1 && ufw status 2>/dev/null | grep -q "Status: active"; then
    say "ufw is active -- opening 80 and 443"
    ufw allow 80/tcp
    ufw allow 443/tcp
fi

# --------------------------------------------------------------------------
# 9. Done
# --------------------------------------------------------------------------

say "Installed. Waiting for the app to answer before declaring victory."
for _ in $(seq 1 60); do
    if curl -fsS -o /dev/null "http://127.0.0.1:${PORT}/"; then
        break
    fi
    sleep 2
done

cat <<EOF

  PaveScan should now be at:  https://${DOMAIN}

  Certificates take a few seconds on first request. Verify with:

      bash ${KIT_DIR}/smoke.sh https://${DOMAIN}

  Logs:      journalctl -u pavescan -f
  Restart:   systemctl restart pavescan

EOF
