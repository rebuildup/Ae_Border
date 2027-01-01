#!/bin/sh
# ae-a8n driver entry for Border (Issue #4).
#
# STATUS: NOT_RUN in this environment (no AE host; see README.md).
# Requirements when executed for real:
#   - ae-a8n driving an isolated After Effects (2020+) on macOS/Windows
#   - candidate plugin binary (this branch) and legacy binary (baseline)
#   - Border_legacy.aep: project saved by the legacy version
#
# Usage: ae-a8n run --ae <path-to-ae> --plugin <candidate.aex> \
#          --legacy-plugin <old.aex> --project <Border_legacy.aep-copy> \
#          --report results-$(date +%Y%m%d).md
#
# This script documents the invocation contract; the ae-a8n runner itself is
# provided by the verification host (ido-bata/ae-a8n). All steps, expected
# results, and failure classifications are defined in README.md.

set -eu

echo "NOT_RUN: this environment has no After Effects host (ADR-0003)." >&2
echo "Execute this driver on an ae-a8n-equipped macOS/Windows host after" >&2
echo "the AE SDK download token is refreshed and candidate binaries are built." >&2
exit 42
