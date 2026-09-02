# Oracle Always Free VM — PaveScan deployment runbook

Written 2026-08-23. Replaces the sizing in
`goals/active/2026-08-17-cloud-migration-SESSION.md`, which says 4 OCPU / 24 GB and is wrong.

**Status: this runbook has not been executed.** There is no Docker, WSL or podman on the
development machine (verified), so the container build and the ARM64 cross-build are written and
statically validated but **not proven**. Everything marked UNVERIFIED below needs one real run.

---

## 0. Why we are moving at all

The live app has been frozen on an Aug-16 build since 2026-08-16. The Streamlit Cloud deployment
webhook has not picked up pushes since 2026-07-16, and the only other way to pick up new code — a console
reboot — would OOM the free tier.

Measured on 2026-08-23 (`.worktrees/deploy-lite`, branch `deploy-lite`, base `4d474f2`):

| stage | RSS | peak |
|---|---|---|
| app shell (streamlit + folium + pandas) | 138 MB | 138 MB |
| + `src.detection.model` imported | 145 MB | 145 MB |
| + `load_ensemble_models("v4")` — 3 models | 650 MB | 650 MB |
| + SegFormer road-gating ONNX session | 788 MB | 846 MB |
| **+ one 2560×1440 inference pass** | **1942 MB** | **1956 MB** |

**~1.96 GB peak against a ~1 GB free-tier ceiling.** That is the migration's whole justification,
and it is a compute problem, not an import problem — see §6.

---

## 1. Provision

**2 OCPU / 12 GB, `VM.Standard.A1.Flex`, Ubuntu 24.04 (aarch64).**

Oracle halved the Always Free ARM tier on 2026-06-15 and began auto-terminating
over-entitlement instances on 2026-08-18. Confirmed against Oracle's current docs 2026-08-23:
Always Free A1 is 1,500 OCPU-hours and 9,000 GB-hours per month — exactly 2 OCPU and 12 GB run
continuously. Asking for 4/24 now gets the instance reclaimed.

12 GB is ~6× the measured 1.96 GB peak, so a single concurrent inference has comfortable headroom.

**Region is permanent.** It cannot be changed after the tenancy is created, and ARM capacity varies
sharply by region — "out of host capacity" on A1.Flex is common. Pick a region that is close and
that currently has A1 capacity; retry provisioning rather than switching region later.

Mohamad creates the account and the instance himself — never hand credentials or payment details
to an agent.

Open ports 80 and 443 in **both** the VCN security list **and** the instance firewall. Ubuntu images
on OCI ship iptables rules that silently drop inbound traffic even when the security list is open:

```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo netfilter-persistent save
```

---

## 2. Build and run

```bash
sudo apt-get update && sudo apt-get install -y docker.io docker-compose-v2
sudo usermod -aG docker $USER && newgrp docker

git clone <repo> pavescan-ai && cd pavescan-ai
docker build -t pavescan .
docker run -d --name pavescan --restart unless-stopped \
  -p 127.0.0.1:8501:8501 \
  -v /opt/pavescan/data/scans:/app/data/scans \
  -v /opt/pavescan/models:/app/models \
  pavescan
```

The image is `python:3.14-slim-trixie`, pinned to the Debian release deliberately: the apt names in
`Dockerfile` / `packages.txt` (`libgl1`, `libglib2.0-0t64`) exist in trixie but not bookworm, and
the reverse is true for the names this file used to carry. A floating base would break the build.

**Weights are not in git** (~232 MB). `app/dashboard.py` fetches them from the `weights-v1.0`
GitHub release on first start. On a server, prefer baking them in — uncomment the
`RUN python scripts/fetch_weights.py` line in the Dockerfile — so a cold container serves
immediately and needs no outbound network. Mount `/opt/pavescan/models` either way so a container
rebuild doesn't re-download.

### ARM64 — UNVERIFIED

Building natively on the VM is aarch64 already, so `docker build` there needs no buildx. Cross
-building from a dev machine does:

```bash
docker buildx build --platform linux/arm64 -t pavescan:arm64 --load .
```

Wheel availability **is** verified: I queried the PyPI JSON API for every pin in
`requirements.txt` on 2026-08-23. Every one resolves to a `linux/aarch64` wheel usable on Python
3.14 — torch 2.11.0, onnxruntime 1.28.0, numpy, pandas, matplotlib, Pillow ship `cp314` aarch64
wheels; opencv ships `cp37-abi3` (stable ABI, forward-compatible); ultralytics, sahi,
ensemble-boxes, streamlit, folium, plotly, xhtml2pdf are pure-Python. So there is no known wheel
blocker. What remains unproven is only that the image builds and serves end to end.

Run `deploy/verify-container.sh` on the VM. That script is the gate.

---

## 3. HTTPS

Caddy, because it gets and renews certificates with no extra steps:

```bash
sudo apt-get install -y caddy
```

`/etc/caddy/Caddyfile`:

```
pavescan.example.com {
    reverse_proxy 127.0.0.1:8501
}
```

```bash
sudo systemctl enable --now caddy
```

Point the DNS A record at the instance's public IP before starting Caddy, or the ACME challenge
fails. The container binds `127.0.0.1` only, so Caddy is the sole public entrypoint.

Streamlit needs websockets; Caddy's `reverse_proxy` upgrades them automatically, so no extra
config. If you swap in nginx you must add the `Upgrade`/`Connection` headers by hand or the app
loads and then hangs with "Please wait...".

---

## 4. Keep-busy — required, not optional

Oracle reclaims an Always Free compute instance when, over a **7-day window**, **all three** of:

- CPU utilization, 95th percentile, **< 20%**
- network utilization **< 20%**
- memory utilization **< 20%** (A1 shapes only)

Confirmed against Oracle's Always Free documentation on 2026-08-23. It is an **AND**, so
**defeating any single limb is sufficient** — and a quiet portfolio app otherwise sits below all
three.

**Defeat the memory limb.** It is by far the cheapest:

- Memory: hold >20% of 12 GB ≈ 2.5 GB resident, permanently. Costs no CPU, no bandwidth, and the
  RAM is idle anyway. Deterministic — it is either held or it isn't.
- CPU: a 95th-percentile ≥20% means being above 20% for more than 5% of the window — about
  8.4 hours per week of real burn. Wasteful and noisy.
- Network: the threshold's baseline is not documented precisely enough to rely on.

`deploy/keep-busy.py` (installed by `deploy/keep-busy.service`) holds a 2.6 GB ballast — ~22% of
12 GB. It *writes* the pages rather than merely allocating them: on Linux an untouched allocation
may never become resident, and a non-resident page does not count toward MemoryUtilization.
Verified locally that a written block grows RSS by its full size. The unit sets
`OOMScoreAdjust=800` so that if the box ever does run short, the kernel kills the ballast before
it kills the app.

Verify after a week with the instance's OCI monitoring graphs — `MemoryUtilization` should sit
above 20% continuously. That is the only real confirmation; do not assume.

---

## 5. Survives reboot

- container: `--restart unless-stopped`
- Caddy + keep-busy: `systemctl enable`
- Docker itself: `sudo systemctl enable docker`

Then actually reboot the VM once and re-run `deploy/verify-container.sh`. A migration that has not
survived one real reboot is not finished.

---

## 6. What this does and does not fix

Fixed on branch `deploy-lite` (2026-08-23): the demo path no longer imports the ML stack.
`demo_map` went from 2.49 s / 392 MB to **0.89 s / 146 MB**, and
`list_missing_or_invalid()` from 137 ms to 0.1 ms on warm reruns. Details in
`deploy/bench/`.

**Not fixed, and not fixable by plumbing:** a real detection pass peaks at ~1.96 GB (§0). That is
model weights plus activations for a 2560×1440 image across three models, and it is why the free
tier cannot host this app no matter how clean the imports are. 12 GB solves it.

If memory ever gets tight on the VM, the levers in order of value:
1. serve detection at a smaller `imgsz` (the 2560×1440 pass dominates the peak),
2. drop V4 to a two-model ensemble,
3. `load_ensemble_models` has no caching — it reloads all three models from disk on every call
   (`app/pages/2_Detection.py`). Caching it is a latency win and bounds peak concurrency.

---

## 7. Fallbacks, in order

1. **Stay on Streamlit Cloud.** $0, but the app sleeps, the redeploy webhook is dead, and a
   console reboot OOMs on the first detection. This is the status quo, not a fix.
2. **Google Cloud Run.** Roughly $0 at this traffic and it can be given 2 GB, but 30–60 s cold
   starts on a torch image.
3. **Hetzner VPS**, ~€4/mo. Last resort; it is the only option here that costs money.

Hugging Face Spaces is ruled out — compute Spaces need PRO at $9/mo.
