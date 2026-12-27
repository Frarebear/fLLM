#!/bin/sh
# Builds the macOS disk image of the desktop app from a bundle folder
# (fllm-app, fllm-rs, variant.txt, LICENSE, NOTICE, THIRD_PARTY.md, licenses/):
#
#   fLLM_<version>_aarch64.dmg   with fLLM.app inside (drag to Applications)
#
# Usage: packaging/build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR
# The app in the image is the same bundle the archive (.tar.gz) carries,
# laid out as fLLM.app/Contents/MacOS. The bundle is NOT signed with a
# developer certificate and NOT notarized: macOS Gatekeeper refuses the
# first open, and the README.txt inside the image says exactly what to do
# (right click, Open; or xattr -cr). Signing needs a paid Developer ID and
# is out of scope for the unsigned build; the .sha256 next to the image
# says which file it is, nothing more (install.sh says the same of the
# engine archives).
set -eu

BUNDLE=${1:?usage: build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR}
VERSION=${2:?usage: build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR}
OUT=${3:?usage: build-macos-dmg.sh BUNDLE_DIR VERSION OUT_DIR}
HERE=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

test -x "$BUNDLE/fllm-app" || { echo "build-macos-dmg.sh: $BUNDLE/fllm-app is missing" >&2; exit 1; }
test -x "$BUNDLE/fllm-rs" || { echo "build-macos-dmg.sh: $BUNDLE/fllm-rs is missing" >&2; exit 1; }
mkdir -p "$OUT"

STAGE="$OUT/.dmgroot"
rm -rf "$STAGE"
APP="$STAGE/fLLM.app"
MACOS="$APP/Contents/MacOS"
RES="$APP/Contents/Resources"
mkdir -p "$MACOS" "$RES"
cp "$BUNDLE/fllm-app" "$MACOS/fllm-app"
cp "$BUNDLE/fllm-rs" "$MACOS/fllm-rs"
for f in variant.txt LICENSE NOTICE THIRD_PARTY.md; do
  if [ -e "$BUNDLE/$f" ]; then cp "$BUNDLE/$f" "$RES/$f"; fi
done
if [ -d "$BUNDLE/licenses" ]; then cp -r "$BUNDLE/licenses" "$RES/licenses"; fi
chmod +x "$MACOS/fllm-app" "$MACOS/fllm-rs"
cp "$HERE/../desktop/native/installer/fllm.png" "$RES/fllm.png" 2>/dev/null || true

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>fLLM</string>
  <key>CFBundleDisplayName</key><string>fLLM</string>
  <key>CFBundleIdentifier</key><string>com.github.marco-lu2508.fllm</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>fllm-app</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF

cat > "$STAGE/README.txt" <<'EOF'
fLLM for macOS (Apple silicon), unsigned build

Drag fLLM.app to your Applications folder, then start it.

This build is not signed with an Apple developer certificate and not
notarized, so macOS Gatekeeper will refuse the first open with a sentence
like "fLLM.app cannot be opened because the developer cannot be verified".

To open it anyway (your decision, for this one app):
  - right click (or Control-click) fLLM.app in Applications and choose
    Open, then Open again in the dialog; or
  - in a terminal:  xattr -cr /Applications/fLLM.app   then open it.

After that first open, macOS starts it like any other app. If a later
macOS update asks again, repeat the right-click Open.

The app starts its server (fllm-rs, inside the app) by itself when no
server answers. Your chats and settings stay in the app's data folder.
EOF
ln -s /Applications "$STAGE/Applications"

hdiutil create -volname "fLLM" -srcfolder "$STAGE" -ov -format UDZO "$OUT/fLLM_${VERSION}_aarch64.dmg" >/dev/null
rm -rf "$STAGE"
echo "built: $OUT/fLLM_${VERSION}_aarch64.dmg"
