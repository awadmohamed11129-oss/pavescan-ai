"""Hold memory above Oracle's Always Free idle-reclaim threshold.

Oracle reclaims an Always Free instance only when, across a 7-day window, CPU
(95th percentile) AND network AND memory are ALL below 20%. Because it is an
AND, holding any single limb above the line is enough.

Memory is the cheapest limb to hold. The RAM is idle anyway, it costs no CPU
and no bandwidth, and it is deterministic: either the pages are resident or
they are not. Defeating the CPU limb instead would mean exceeding 20% for more
than 5% of the window -- roughly 8.4 hours of real burn per week -- and the
network limb's baseline is not documented precisely enough to rely on.

Pages are written, not merely allocated: on Linux an untouched allocation may
never become resident, and a page that is not resident does not count toward
MemoryUtilization.

Verify a week after deploying, on the instance's OCI monitoring graphs:
MemoryUtilization must stay above 20% continuously. That is the only real
confirmation.
"""

import os
import sys
import time

# 2.6 GB of the Always Free 12 GB is ~22%, comfortably over the 20% line
# without crowding the app (measured peak for one inference pass: ~1.96 GB).
DEFAULT_MB = 2600


def main() -> int:
    megabytes = int(os.environ.get("KEEP_BUSY_MB", DEFAULT_MB))

    # bytearray(b"\x01" * n) allocates and writes in one step, so every page is
    # resident immediately. Verified: a 256 MB block grows RSS by 256 MB.
    ballast = bytearray(b"\x01" * (megabytes * 1024 * 1024))

    print(f"[keep-busy] holding {megabytes} MB resident", flush=True)

    try:
        while True:
            # Re-touch one page an hour so the kernel cannot decide the whole
            # region is cold and swap it out from under us.
            ballast[0] = (ballast[0] + 1) % 256
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
