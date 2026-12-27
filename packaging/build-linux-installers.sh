#!/bin/sh
# Builds the two Linux installers of the desktop app from a bundle folder
# (fllm-app, fllm-rs, variant.txt, LICENSE, NOTICE, THIRD_PARTY.md, licenses/):
#
#   fLLM_<version>_x86_64.AppImage   the standard bundle as an AppImage (one file, no install)
#   fllm_<version>_amd64.deb         the same bundle as a Debian package (/opt/fllm, menu entry, icon)
#
# Usage: packaging/build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR
# The AppImage needs appimagetool (https://appimagetool.org): the script
# downloads the official x86_64 build into OUT_DIR when it is not on the PATH
# ($APPIMAGETOOL overrides). APPIMAGE_EXTRACT_AND_RUN=1 is set for the test
# extraction, so the build also works on a machine without FUSE; the file
# itself says (in its desktop entry and the README of the package) that it
# needs FUSE or the extraction flag. Nothing here needs root: the deb is
# built with dpkg-deb --build from a staging tree.
set -eu

BUNDLE=${1:?usage: build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR}
VERSION=${2:?usage: build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR}
OUT=${3:?usage: build-linux-installers.sh BUNDLE_DIR VERSION OUT_DIR}
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
ICON="$HERE/../desktop/native/installer/fllm.png"
DESKTOP="$HERE/fllm.desktop"

test -x "$BUNDLE/fllm-app" || { echo "build-linux-installers.sh: $BUNDLE/fllm-app is missing" >&2; exit 1; }
test -x "$BUNDLE/fllm-rs" || { echo "build-linux-installers.sh: $BUNDLE/fllm-rs is missing" >&2; exit 1; }
mkdir -p "$OUT"

# --- the AppImage ---------------------------------------------------------
APPDIR="$OUT/.AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/share/icons/hicolor/256x256/apps" "$APPDIR/usr/share/applications"
for f in fllm-app fllm-rs variant.txt README.txt LICENSE NOTICE THIRD_PARTY.md; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$APPDIR/usr/bin/$f"; fi
done
if [ -d "$BUNDLE/licenses" ]; then cp -r "$BUNDLE/licenses" "$APPDIR/usr/bin/licenses"; fi
chmod +x "$APPDIR/usr/bin/fllm-app" "$APPDIR/usr/bin/fllm-rs"
cp "$ICON" "$APPDIR/usr/share/icons/hicolor/256x256/apps/fllm.png"
cp "$ICON" "$APPDIR/fllm.png"
cp "$DESKTOP" "$APPDIR/usr/share/applications/fllm.desktop"
cp "$DESKTOP" "$APPDIR/fllm.desktop"
cat > "$APPDIR/AppRun" <<'EOS'
#!/bin/sh
cd "$(dirname "$0")/usr/bin" || exit 1
exec ./fllm-app "$@"
EOS
chmod +x "$APPDIR/AppRun"

TOOL=${APPIMAGETOOL:-}
if [ -z "$TOOL" ] && command -v appimagetool >/dev/null 2>&1; then TOOL=appimagetool; fi
if [ -z "$TOOL" ]; then
  TOOL="$OUT/appimagetool-x86_64.AppImage"
  if [ ! -x "$TOOL" ]; then
    url="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
    if command -v curl >/dev/null 2>&1; then curl -fsSL -o "$TOOL" "$url";
    elif command -v wget >/dev/null 2>&1; then wget -q -O "$TOOL" "$url";
    else echo "build-linux-installers.sh: need curl or wget for appimagetool (or set APPIMAGETOOL)" >&2; exit 1; fi
  fi
  chmod +x "$TOOL"
fi
export APPIMAGE_EXTRACT_AND_RUN=1
"$TOOL" "$APPDIR" "$OUT/fLLM_${VERSION}_x86_64.AppImage" >/dev/null
chmod +x "$OUT/fLLM_${VERSION}_x86_64.AppImage"
rm -rf "$APPDIR"
echo "built: $OUT/fLLM_${VERSION}_x86_64.AppImage"

# --- the .deb -------------------------------------------------------------
PKG="$OUT/.debroot"
rm -rf "$PKG"
mkdir -p "$PKG/DEBIAN" "$PKG/opt/fllm" "$PKG/usr/share/applications" "$PKG/usr/share/icons/hicolor/256x256/apps" "$PKG/usr/share/doc/fllm"
for f in fllm-app fllm-rs variant.txt README.txt; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$PKG/opt/fllm/$f"; fi
done
if [ -d "$BUNDLE/licenses" ]; then cp -r "$BUNDLE/licenses" "$PKG/opt/fllm/licenses"; fi
chmod +x "$PKG/opt/fllm/fllm-app" "$PKG/opt/fllm/fllm-rs"
cp "$DESKTOP" "$PKG/usr/share/applications/fllm.desktop"
cp "$ICON" "$PKG/usr/share/icons/hicolor/256x256/apps/fllm.png"
for f in LICENSE NOTICE THIRD_PARTY.md; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$PKG/usr/share/doc/fllm/$f"; fi
done
cat > "$PKG/DEBIAN/control" <<EOF
Package: fllm
Version: $VERSION
Section: utils
Priority: optional
Architecture: amd64
Maintainer: Marco Lutz <marco.lutz09@gmail.com>
Description: fLLM desktop app (native, no web view)
 The desktop app with its server: start fllm-app; when no server answers it
 starts the engine (fllm-rs, in /opt/fllm) by itself. The standard engine
 (CPU and Vulkan) is in the package; on the first start the app downloads
 the engine that fits your graphics card.
Homepage: https://github.com/Marco-Lu2508/fLLM
EOF
cat > "$PKG/DEBIAN/postinst" <<'EOS'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then update-desktop-database -q /usr/share/applications || true; fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true; fi
exit 0
EOS
cat > "$PKG/DEBIAN/postrm" <<'EOS'
#!/bin/sh
set -e
if [ "$1" = "purge" ]; then rm -rf /opt/fllm; fi
exit 0
EOS
chmod 755 "$PKG/DEBIAN/postinst" "$PKG/DEBIAN/postrm"
dpkg-deb --root-owner-group --build "$PKG" "$OUT/fllm_${VERSION}_amd64.deb" >/dev/null
rm -rf "$PKG"
echo "built: $OUT/fllm_${VERSION}_amd64.deb"
