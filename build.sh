#!/bin/bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
APP_NAME="LLM 算力计算"
APP_BUNDLE="${PROJECT_DIR}/${APP_NAME}.app"
EXECUTABLE_NAME="LLMComputeCalculator"

SOURCES=(
  "${PROJECT_DIR}/Sources/Models.swift"
  "${PROJECT_DIR}/Sources/CatalogData.swift"
  "${PROJECT_DIR}/Sources/ComputeEngine.swift"
  "${PROJECT_DIR}/Sources/ModelHubService.swift"
  "${PROJECT_DIR}/Sources/ModelHubPickerView.swift"
  "${PROJECT_DIR}/Sources/ReportExporter.swift"
  "${PROJECT_DIR}/Sources/CalculatorView.swift"
  "${PROJECT_DIR}/Sources/BenchmarkCardsView.swift"
  "${PROJECT_DIR}/Sources/HardwareCatalogView.swift"
  "${PROJECT_DIR}/Sources/AlgorithmDocsView.swift"
  "${PROJECT_DIR}/Sources/AppMain.swift"
)

echo "正在编译 ${APP_NAME} (Universal: Apple Silicon + Intel)..."
mkdir -p "${APP_BUNDLE}/Contents/MacOS" "${APP_BUNDLE}/Contents/Resources"

cp "${PROJECT_DIR}/Info.plist" "${APP_BUNDLE}/Contents/Info.plist"
if [ -f "${PROJECT_DIR}/AppIcon.icns" ]; then
  cp "${PROJECT_DIR}/AppIcon.icns" "${APP_BUNDLE}/Contents/Resources/AppIcon.icns"
fi

swiftc -O -target arm64-apple-macosx14.0 -parse-as-library -framework SwiftUI -framework AppKit \
  "${SOURCES[@]}" -o "/tmp/${EXECUTABLE_NAME}_arm64"

if swiftc -O -target x86_64-apple-macosx14.0 -parse-as-library -framework SwiftUI -framework AppKit \
  "${SOURCES[@]}" -o "/tmp/${EXECUTABLE_NAME}_x86_64" 2>/dev/null; then
  lipo -create "/tmp/${EXECUTABLE_NAME}_arm64" "/tmp/${EXECUTABLE_NAME}_x86_64" \
    -output "${APP_BUNDLE}/Contents/MacOS/${EXECUTABLE_NAME}"
  rm -f "/tmp/${EXECUTABLE_NAME}_arm64" "/tmp/${EXECUTABLE_NAME}_x86_64"
else
  mv "/tmp/${EXECUTABLE_NAME}_arm64" "${APP_BUNDLE}/Contents/MacOS/${EXECUTABLE_NAME}"
fi

chmod +x "${APP_BUNDLE}/Contents/MacOS/${EXECUTABLE_NAME}"
codesign --force --deep --sign - "${APP_BUNDLE}" 2>/dev/null || true
touch "${APP_BUNDLE}"

echo "✅ 编译完成: ${APP_BUNDLE}"
lipo -info "${APP_BUNDLE}/Contents/MacOS/${EXECUTABLE_NAME}"
