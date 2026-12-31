#!/usr/bin/env bash
# Install gpuq in system mode (one root daemon for all users).
# Run it yourself, as root:   sudo ./install.sh            (or --dry-run first)
# What it does, and nothing more:
#   1. creates the group "gpuq" (operators: may change the shared GPU set and core pool)
#   2. copies the code to /opt/gpuq (owned by root, not writable by users) and
#      compiles it there
#   3. installs the commands /usr/local/bin/gq and /usr/local/bin/gpuq
#   4. writes /etc/gpuq/system: clients then never fall back to a private
#      queue when the daemon is down (they report the problem instead)
#   5. installs and starts the systemd unit gpuq.service
#      (state in /var/lib/gpuq, socket /run/gpuq/gpuq.sock)
#   6. writes /opt/gpuq/VERSION: the version, the git commit of the source (if
#      it is a git checkout) and the date (gq version shows it)
# To update later from GitHub: sudo gq upgrade (it fetches a fresh copy into a
# root-only folder and runs that copy's install.sh).
# Install from a copy that only root can change (for example a fresh clone in
# /root or /usr/src). The code runs as root: if a user can edit the source
# folder, that user controls root. The script refuses such a folder unless
# you give --force-source.
set -euo pipefail

DRY=0; FORCE_SRC=0; TEST=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1;;
    --force-source) FORCE_SRC=1;;
    --test) TEST=1;;
    *) echo "install.sh: unknown option $a (use --dry-run or --force-source)" >&2; exit 2;;
  esac
done
if [[ $TEST == 1 && $DRY == 0 ]]; then
  echo "install.sh: --test only works with --dry-run" >&2; exit 2
fi
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX=/opt/gpuq
UNIT=/etc/systemd/system/gpuq.service

run() {
  echo "+ $*"
  if [[ $DRY == 0 ]]; then "$@"; fi
}

if [[ $DRY == 0 && $EUID -ne 0 ]]; then
  echo "install.sh: run as root (sudo ./install.sh), or use --dry-run to see the steps" >&2
  exit 1
fi
if [[ $TEST == 0 ]] && grep -qs '^package=' "$PREFIX/VERSION"; then
  echo "install.sh: gpuq is installed as a package here: upgrade the package, or first" \
    "run: sudo apt remove gpuq" >&2
  exit 1
fi
command -v systemctl >/dev/null || { echo "install.sh: systemd is required" >&2; exit 1; }
/usr/bin/python3 -c 'import sys; sys.exit(sys.version_info < (3, 9))' \
  || { echo "install.sh: /usr/bin/python3 must be 3.9 or newer" >&2; exit 1; }

# The source must not be changeable by anyone but root (the code runs as root).
# Checked: every file, folder and link of the source tree (hidden ones too),
# where each link points, and every parent folder up to /. Any problem,
# including a find error, refuses the install, also in a dry run, unless
# --force-source. Test hooks, read only with --test (which needs --dry-run):
# GPUQ_INSTALL_OWNER (expected owner, default root) and GPUQ_INSTALL_TOP (the
# highest parent to check, default /). Everything is copied from the checked
# physical path ($REAL), never through a symbolic link.
OWNER=root; TOP=/
if [[ $TEST == 1 ]]; then
  OWNER="${GPUQ_INSTALL_OWNER:-root}"
  TOP="$(cd "${GPUQ_INSTALL_TOP:-/}" && pwd -P)"
fi
REAL="$(cd -P "$SRC" && pwd -P)"
problems=()
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
if ! find "$REAL" \( ! -user "$OWNER" -o \( ! -type l -perm /022 \) \) -print0 \
       >"$tmp/bad" 2>"$tmp/err"; then
  problems+=("cannot check the whole tree: $(head -c 300 "$tmp/err")")
fi
while IFS= read -r -d '' f; do
  problems+=("$f (not owned by $OWNER, or writable by group or others)")
done <"$tmp/bad"
if ! find "$REAL" -type l -print0 >"$tmp/links" 2>"$tmp/err"; then
  problems+=("cannot list the links: $(head -c 300 "$tmp/err")")
fi
while IFS= read -r -d '' l; do
  t="$(readlink -f -- "$l" || true)"
  case "$t" in
    "$REAL"/*) ;;
    *) problems+=("$l (a link to ${t:-nowhere}, outside the source folder)");;
  esac
done <"$tmp/links"
d="$REAL"
while [[ "$d" != "/" && "$d" != "$TOP" ]]; do
  d="$(dirname "$d")"
  read -r owner mode < <(stat -c '%U %a' -- "$d")
  if [[ "$owner" != root && "$owner" != "$OWNER" ]] || \
     { (( 8#$mode & 8#022 )) && ! (( 8#$mode & 8#1000 )); }; then
    problems+=("$d (a parent folder: owned by $owner, mode $mode)")
  fi
done
if (( ${#problems[@]} )); then
  echo "install.sh: refusing the source folder $REAL:" >&2
  printf '  %s\n' "${problems[@]:0:10}" >&2
  echo "  A user who can change these would control the root daemon. Copy only the needed" >&2
  echo "  files to a root-only folder first, e.g.:" >&2
  echo "    sudo mkdir -m 0755 /root/gpuq-src && sudo cp -r $REAL/{install.sh,uninstall.sh,LICENSE,bin,gpuq,systemd} /root/gpuq-src/" >&2
  echo "    sudo /root/gpuq-src/install.sh" >&2
  if [[ $FORCE_SRC == 0 ]]; then
    echo "  (or run again with --force-source if you trust every user who can write here)" >&2
    exit 1
  fi
fi

SRC="$REAL"  # from here on, only the checked path

# The git commit of the source, read from its files: no git process, so no
# repository setting of the source runs. "unknown" if it is no git checkout.
head_commit() {
  local g="$1/.git" h r
  [[ -f "$g/HEAD" ]] || { echo unknown; return; }
  h="$(head -c 200 "$g/HEAD")"
  if [[ "$h" == "ref: "* ]]; then
    r="${h#ref: }"
    if [[ ! "$r" =~ ^refs/[A-Za-z0-9._/-]+$ || "$r" == *..* ]]; then echo unknown; return; fi
    if [[ -f "$g/$r" ]]; then h="$(head -c 64 "$g/$r")"
    else h="$(grep -m1 -- " $r\$" "$g/packed-refs" 2>/dev/null | cut -c1-40 || true)"; fi
  fi
  h="${h%%[[:space:]]*}"
  if [[ "$h" =~ ^[0-9a-f]{40}$ ]]; then echo "$h"; else echo unknown; fi
}
COMMIT="$(head_commit "$SRC")"
VERSION="$(sed -n 's/^__version__ = "\([0-9A-Za-z.+-]*\)"$/\1/p' "$SRC/gpuq/__init__.py")"
echo "== gpuq system install$([[ $DRY == 1 ]] && echo ' (dry run: nothing is changed)')"
getent group gpuq >/dev/null || run groupadd --system gpuq
# On an upgrade, stop the daemon while its files change (jobs keep running:
# they are transient units of their own; the new daemon adopts them).
if systemctl is-active --quiet gpuq.service 2>/dev/null; then run systemctl stop gpuq.service; fi
# A fresh copy: files removed from the source are removed here too.
run rm -rf "$PREFIX/gpuq"
run install -d -m 0755 -o root -g root "$PREFIX" "$PREFIX/gpuq" "$PREFIX/gpuq/web" "$PREFIX/gpuq/fillsite" "$PREFIX/bin"
for f in "$SRC"/gpuq/*.py; do
  run install -m 0644 -o root -g root "$f" "$PREFIX/gpuq/"
done
for f in index.html app.js app.css; do
  run install -m 0644 -o root -g root "$SRC/gpuq/web/$f" "$PREFIX/gpuq/web/"
done
run install -m 0644 -o root -g root "$SRC/gpuq/fillsite/sitecustomize.py" "$PREFIX/gpuq/fillsite/"
# Bytecode that every user can read. Else the daemon writes it (UMask=0077) for
# itself alone, and each gq command compiles all of gpuq again (160 ms, not 70).
umask 022
run /usr/bin/python3 -I -m compileall -q "$PREFIX/gpuq"
run install -m 0755 -o root -g root "$SRC/bin/gq" "$PREFIX/bin/gq"
run install -m 0755 -o root -g root "$SRC/bin/gpuq" "$PREFIX/bin/gpuq"  # its name makes it a prefix
run install -m 0644 -o root -g root "$SRC/LICENSE" "$PREFIX/LICENSE"
echo "+ write $PREFIX/VERSION (gpuq ${VERSION:-?}, commit $COMMIT)"
if [[ $DRY == 0 ]]; then
  printf 'version=%s\ncommit=%s\ninstalled=%s\n' "${VERSION:-unknown}" "$COMMIT" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$PREFIX/VERSION"
  chmod 0644 "$PREFIX/VERSION"
fi
for name in gq gpuq; do
  echo "+ write /usr/local/bin/$name"
  if [[ $DRY == 0 ]]; then
    printf '#!/bin/sh\nexec /usr/bin/python3 -I %s/bin/%s "$@"\n' "$PREFIX" "$name" > "/usr/local/bin/$name"
    chmod 0755 "/usr/local/bin/$name"
  fi
done
run install -d -m 0755 -o root -g root /etc/gpuq
echo "+ write /etc/gpuq/system (marker: this machine uses the gpuq system daemon)"
if [[ $DRY == 0 ]]; then
  echo "# gpuq system install. Clients refuse a private queue while this file exists." \
    > /etc/gpuq/system
  chmod 0644 /etc/gpuq/system
fi
run install -m 0644 -o root -g root "$SRC/systemd/gpuq.service" "$UNIT"
run install -d -m 0755 -o root -g root /etc/systemd/system/gpuq-.slice.d
run install -m 0644 -o root -g root "$SRC/systemd/gpuq-slice.conf" /etc/systemd/system/gpuq-.slice.d/10-gpuq.conf
run systemctl daemon-reload
run systemctl enable gpuq.service
run systemctl restart gpuq.service

cat <<MSG

Done. Next steps:
  - check it:             systemctl status gpuq ; gq doctor
  - add an operator:      usermod -aG gpuq USERNAME   (may change GPUs and cores)
  - set the shared GPUs:  gq gpus 1,2,3      (as root or an operator)
  - set the core pool:    gq cores 48-191 --reserve 48-49
Users need nothing else: they put gpuq in front of their usual command,
  e.g.  gpuq nohup python train.py > train.log 2>&1 &
(gq init once sets their defaults; gq ui shows the queue.)
MSG
