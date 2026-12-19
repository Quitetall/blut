#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Build the Leptos dashboard (ui/) to wasm32 and stage it in ui/dist/, where
# blut-web's build.rs embeds it into the binary (ADR 0083: one binary, zero
# deploy steps). Then build blut-web; set BLUT_WEB_REQUIRE_UI=1 to make that
# build fail rather than embed the API-only stub.
#
# Needs the wasm32-unknown-unknown target and the wasm-bindgen-cli whose
# version equals the `wasm-bindgen = "=X"` pin in ui/Cargo.toml (the CLI and
# the crate must match exactly or the emitted JS glue is rejected). This
# script reads the pin and refuses any other CLI version:
#
#   rustup target add wasm32-unknown-unknown
#   cargo install wasm-bindgen-cli --locked --version "$(bash scripts/build_ui.sh --wasm-bindgen-version)"
#   bash scripts/build_ui.sh && BLUT_WEB_REQUIRE_UI=1 cargo build --release
#
# `--wasm-bindgen-version` prints the pinned version and exits.
set -euo pipefail
cd "$(dirname "$0")/../ui"

pinned=$(sed -n 's/^wasm-bindgen = "=\([0-9][0-9.]*\)"$/\1/p' Cargo.toml)
if [ -z "$pinned" ]; then
  echo "build_ui.sh: no 'wasm-bindgen = \"=X\"' pin in ui/Cargo.toml" >&2
  exit 1
fi
if [ "${1:-}" = "--wasm-bindgen-version" ]; then
  echo "$pinned"
  exit 0
fi

have=$(wasm-bindgen --version 2>/dev/null | awk '{print $2}' || true)
if [ "$have" != "$pinned" ]; then
  echo "build_ui.sh: wasm-bindgen-cli ${have:-missing}, but ui/Cargo.toml pins $pinned." >&2
  echo "  cargo install wasm-bindgen-cli --locked --version $pinned" >&2
  exit 1
fi

cargo build --locked --release --target wasm32-unknown-unknown
rm -rf dist && mkdir -p dist
wasm-bindgen --target web --no-typescript --out-dir dist --out-name blut_web_ui \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/blut-web-ui.wasm"
cp index.html dist/index.html
echo "ui bundle staged: $(du -sh dist | cut -f1) in ui/dist/"
