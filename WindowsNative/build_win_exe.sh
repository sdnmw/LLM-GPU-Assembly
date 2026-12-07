#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

export DOTNET_ROOT="/opt/homebrew/opt/dotnet@8/libexec"
export PATH="/opt/homebrew/opt/dotnet@8/bin:$PATH"

cd "$SCRIPT_DIR"
dotnet publish -r win-x64 -c Release --self-contained true \
  -p:PublishSingleFile=true \
  -p:IncludeNativeLibrariesForSelfExtract=true \
  -p:EnableCompressionInSingleFile=true \
  -p:DebugType=none \
  -p:DebugSymbols=false \
  -o "$SCRIPT_DIR/publish/win-x64"

cp "$SCRIPT_DIR/publish/win-x64/LLMComputeCalculator.exe" "$ROOT_DIR/LLM算力计算.exe"
ls -lh "$ROOT_DIR/LLM算力计算.exe"
file "$ROOT_DIR/LLM算力计算.exe"
