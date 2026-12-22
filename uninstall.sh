#!/usr/bin/env bash
# Remove the gpuq system install. Running jobs are NOT killed (they finish on
# their own). Clients use private mode again (no marker in /etc/gpuq).
# The private job files (commands and environments, which may hold tokens:
# /var/lib/gpuq/specs, launch and helper) are always deleted: without
# the daemon nothing would delete them after 7 days. Use --purge to also
# delete the rest of the state (/var/lib/gpuq: history) and the group "gpuq".
# Use --dry-run to see the steps.
set -euo pipefail
DRY=0; PURGE=0
for a in "$@"; do
  case "$a" in --dry-run) DRY=1;; --purge) PURGE=1;; *) echo "unknown option $a" >&2; exit 2;; esac
done
run() { echo "+ $*"; if [[ $DRY == 0 ]]; then "$@"; fi; }
if [[ $DRY == 0 && $EUID -ne 0 ]]; then
  echo "uninstall.sh: run as root, or use --dry-run" >&2; exit 1
fi
if grep -qs '^package=' /opt/gpuq/VERSION; then
  echo "uninstall.sh: gpuq is installed as a package here: sudo apt remove gpuq (or purge)" >&2; exit 1
fi
run systemctl disable --now gpuq.service || true
run rm -f /etc/systemd/system/gpuq.service /etc/systemd/system/gpuq-.slice.d/10-gpuq.conf /usr/local/bin/gq /usr/local/bin/gpuq /etc/gpuq/system
run rm -rf /opt/gpuq
run systemctl daemon-reload
run rm -rf /var/lib/gpuq/specs /var/lib/gpuq/launch /var/lib/gpuq/helper
if [[ $PURGE == 1 ]]; then
  run rm -rf /var/lib/gpuq
  getent group gpuq >/dev/null && run groupdel gpuq
fi
echo "gpuq removed.$([[ $PURGE == 0 ]] && echo ' Job files deleted; history kept in /var/lib/gpuq: it still holds command lines and paths (use --purge to delete it).')"
