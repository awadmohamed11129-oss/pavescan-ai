# Pinned to the Debian release, not just the Python version. The apt package
# names below differ between Debian 12 and 13 (libgl1-mesa-glx and
# libglib2.0-0 do not exist in trixie; libglib2.0-0t64 does not exist in
# bookworm), so letting the base image float would silently break the build.
# 3.14 matches the dev venv (3.14.5) and the README; this file was on 3.11.
FROM python:3.14-slim-trixie

# Runtime libraries only:
#   ffmpeg           - src/video/gps.py and sampling.py shell out to
#                      ffmpeg/ffprobe for frame extraction and OSD reads
#   libgl1, libglib2 - OpenCV's shared-object dependencies
# The previous list also carried libcairo2, libpango-1.0-0, libpangocairo-1.0-0
# (and packages.txt carried libcairo2-dev + pkg-config). Those are WeasyPrint
# dependencies, and WeasyPrint is not used: PDF generation goes through
# xhtml2pdf/reportlab (src/reporting/generator.py). Dropped.
# Keep this list identical to packages.txt, which is Streamlit Cloud's apt layer.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0t64 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Model weights (~232 MB) are not in git. dashboard.py fetches them from the
# GitHub Release on first start. To bake them into the image instead -- which
# is what you want on the Oracle VM, so a cold container serves immediately and
# needs no outbound network -- uncomment:
# RUN python scripts/fetch_weights.py

# Scan data (clips, frames, results) must survive container restarts
VOLUME /app/data/scans
EXPOSE 8501
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
