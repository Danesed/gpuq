#!/usr/bin/env bash
# Build the Debian/Ubuntu package dist/gpuq_VERSION_all.deb: the files that
# install.sh copies, in the same places, so it can also take over its install.
# Needs dpkg-deb; no root.
set -euo pipefail
umask 022
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VERSION="$(sed -n 's/^__version__ = "\([0-9A-Za-z.+~]*\)"$/\1/p' gpuq/__init__.py)"
COMMIT=unknown
if [[ -e .git && -z "$(git status --porcelain -- gpuq bin systemd packaging LICENSE)" ]]; then
  COMMIT="$(git rev-parse HEAD)"
  SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"; export SOURCE_DATE_EPOCH  # the same bytes each time
fi
T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
D="$T/gpuq"
install -d "$D"/{DEBIAN,opt/gpuq/{bin,gpuq/web,gpuq/fillsite},usr/bin,usr/lib/systemd/system,usr/share/doc/gpuq}
install -m 0644 gpuq/*.py "$D/opt/gpuq/gpuq/"
install -m 0644 gpuq/web/{index.html,app.js,app.css} "$D/opt/gpuq/gpuq/web/"
install -m 0644 gpuq/fillsite/sitecustomize.py "$D/opt/gpuq/gpuq/fillsite/"
install -m 0755 bin/gq bin/gpuq "$D/opt/gpuq/bin/"
install -m 0644 LICENSE "$D/opt/gpuq/"
install -m 0644 LICENSE "$D/usr/share/doc/gpuq/copyright"
install -m 0644 systemd/gpuq.service "$D/usr/lib/systemd/system/"
install -Dm 0644 systemd/gpuq-slice.conf "$D/usr/lib/systemd/system/gpuq-.slice.d/10-gpuq.conf"
printf 'version=%s\ncommit=%s\npackage=deb\n' "$VERSION" "$COMMIT" > "$D/opt/gpuq/VERSION"
for name in gq gpuq; do
  printf '#!/bin/sh\nexec /usr/bin/python3 -I /opt/gpuq/bin/%s "$@"\n' "$name" > "$D/usr/bin/$name"
  chmod 0755 "$D/usr/bin/$name"
done
install -m 0755 packaging/deb/{preinst,postinst,prerm,postrm} "$D/DEBIAN/"
sed "s/@VERSION@/$VERSION/; s/@SIZE@/$(du -sk "$D/opt" "$D/usr" | awk '{s += $1} END {print s}')/" \
  packaging/deb/control > "$D/DEBIAN/control"
mkdir -p dist
dpkg-deb --root-owner-group -Zxz --build "$D" "dist/gpuq_${VERSION}_all.deb"
