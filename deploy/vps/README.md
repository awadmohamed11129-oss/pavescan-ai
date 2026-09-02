# PaveScan on a VPS — Ubuntu 24.04, no Docker

The live Streamlit Cloud app has been frozen on the Aug-16 build since
2026-08-16: the redeploy webhook has been dead since 2026-07-16, and a console
reboot would OOM the 1 GB free tier on the first real inference. This kit is an
implemented path to a small paid box where the full V4 ensemble, road gating
and both judges fit. It is not the current live deployment.

**Target: Hetzner CX22** — 2 vCPU, 4 GB, 40 GB, x86_64, about €4/mo, PayPal
accepted. Fallback: DigitalOcean 4 GB on the GitHub Student Pack credit.

**No Docker on purpose.** There is no container runtime on the development
machine, so an image could be written but never built or tested. Plain apt +
uv + systemd + Caddy is a path that was actually dry-run against this repo.
`../ORACLE-RUNBOOK.md` still holds the memory measurements and the Caddy notes,
which is where they came from; its Docker and ARM sections do not apply here,
and its keep-busy section is Oracle-specific — Hetzner does not reclaim idle
instances, so nothing needs to hold ballast RAM.

## Preflight

From a repository checkout, before a server exists:

```bash
bash deploy/vps/dryrun.sh
```

The dry run checks every repository path the install uses, agreement between
the install script and systemd unit, dependency pins, Unix line endings, and
the external downloads when network access is available. Use
`SKIP_NETWORK=1 bash deploy/vps/dryrun.sh` for the repository-only checks. A
passing dry run does not prove that the service works on a server; that is what
`smoke.sh` and the reboot gate are for.

## Install

On a fresh server, as root:

```bash
apt-get update && apt-get install -y git
mkdir -p /opt/pavescan
git clone https://github.com/awadmohamed11129-oss/pavescan-ai.git /opt/pavescan/app
bash /opt/pavescan/app/deploy/vps/install.sh
```

Then verify:

```bash
bash /opt/pavescan/app/deploy/vps/smoke.sh
```

Re-running `install.sh` is safe: it updates the checkout, re-syncs dependencies
and restarts the service, and it does not touch `data/scans`.

## What is in here

| File | Does |
|---|---|
| `install.sh` | The whole install: apt packages, Caddy, swap, the `pavescan` user, the checkout, uv + Python 3.14 + pinned requirements, model weights, systemd, Caddy config. |
| `pavescan.service` | systemd unit. `Restart=always`, `WantedBy=multi-user.target`, so it comes back after a crash and after a reboot. Binds 127.0.0.1 — Caddy is the only public entrypoint. |
| `Caddyfile` | Site config with `__DOMAIN__` / `__PORT__` placeholders that `install.sh` substitutes. Automatic HTTPS. |
| `smoke.sh` | Post-install gate. Services up and enabled, HTTPS health, checkout matches origin/master, all five weights sha256-valid, one real V4 inference, and a bundled-demo Report with named streets. Exits non-zero on any failure. |
| `dryrun.sh` | Runs on any machine with a checkout, before there is a server. Checks every repo path and external URL the kit reaches for, and the places where two files must agree. |

## Settings

All are environment variables with working defaults:

| Variable | Default | Notes |
|---|---|---|
| `DOMAIN` | `<ip-with-dashes>.sslip.io` | sslip.io resolves the name to the IP baked into it, so HTTPS works with no domain to buy and no DNS to configure. Set a real name here later and re-run. |
| `REPO_REF` | `master` | |
| `APP_HOME` / `APP_DIR` | `/opt/pavescan`, `/opt/pavescan/app` | |
| `PORT` | `8501` | Loopback only. |
| `SWAP_SIZE` | `2G` | |
| `PYTHON_VERSION` | `3.14` | Matches the dev venv; uv fetches it. Ubuntu 24.04 ships 3.12. |

## Two things worth knowing before you read the older notes

**All five model weights are on the GitHub release.** Including
`roadseg_segformer_b2.onnx` (112 MB). The roadmap said it was missing and that
the kit would need an `scp` from the development machine or a
`gh release upload` first — that is not true, and `dryrun.sh` HEAD-checks every
asset so the claim stays checked rather than assumed. `install.sh` just runs
`scripts/fetch_weights.py`, which verifies each sha256 and deletes anything
that fails, so a truncated download can never be served.

**Memory is why this box costs money.** One 2560×1440 inference pass peaks
around 1.96 GB (measured 2026-08-23, `../ORACLE-RUNBOOK.md` §0). That is model
weights plus activations across three models and the ONNX road-gating session,
and no amount of import hygiene changes it. 4 GB fits it with room; 1 GB never
could. The unit sets `MemoryHigh=3G` to throttle rather than `MemoryMax`, which
would OOM-kill a request instead of slowing it, and `install.sh` adds 2 GB of
swap as insurance against two visitors arriving at once.

## What this kit does not do

- It does not touch the Streamlit Cloud app. That URL keeps serving the old
  build until someone decides to retire it.
- It does not update the README or the portfolio links. That is a separate,
  reviewed change.
- It has not been run on a real server yet. Everything here is dry-run clean
  and shellcheck clean, which is not the same as proven. The deploy is not
  finished until `smoke.sh` passes on the box **and** the box has survived one
  real `sudo reboot`.
