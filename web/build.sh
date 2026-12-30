#!/bin/sh
set -eu
cd "$(dirname "$0")"
cargo build --release --target wasm32-unknown-unknown
wasm-bindgen --target web --no-typescript --remove-name-section --remove-producers-section \
  --out-dir page/detector ../target/wasm32-unknown-unknown/release/language_detector_web.wasm
