#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_NAME="LLM 算力计算"
APP_BUNDLE="${PROJECT_DIR}/${APP_NAME}.app"
DMG_PATH="${PROJECT_DIR}/${APP_NAME}.dmg"
STAGING="$(mktemp -d)"

trap 'rm -rf "${STAGING}"' EXIT

if [ ! -d "${APP_BUNDLE}" ]; then
  echo "未找到 ${APP_BUNDLE}，请先运行 build.sh"
  exit 1
fi

cp -R "${APP_BUNDLE}" "${STAGING}/"
ln -s /Applications "${STAGING}/Applications"

rm -f "${DMG_PATH}"
if diskutil image create from "${STAGING}" --volumeName "${APP_NAME}" --format UDZO "${DMG_PATH}" 2>/dev/null; then
  echo "✅ DMG 已生成: ${DMG_PATH}"
else
  hdiutil create -volname "${APP_NAME}" -srcfolder "${STAGING}" -ov -format UDZO "${DMG_PATH}"
  echo "✅ DMG 已生成: ${DMG_PATH}"
fi
