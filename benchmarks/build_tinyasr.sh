#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

revision=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
out="$PWD/models/reference/tinyasr-native"
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT

# Fetch the library without the bundled model packs.
git init -q "$src"
git -C "$src" remote add origin https://github.com/dkaraush/tinyasr.git
git -C "$src" sparse-checkout set src include
git -C "$src" fetch --depth 1 --filter=blob:none origin "$revision"
git -C "$src" checkout -q --detach FETCH_HEAD
cargo rustc --manifest-path "$src/Cargo.toml" --target-dir "$src/target" --release --features c-api --lib --crate-type cdylib
mkdir -p "$out"
case "$(uname -s)" in
    Darwin) lib=libtinyasr.dylib ;;
    *) lib=libtinyasr.so ;;
esac
cp "$src/target/release/$lib" "$out/libtinyasr"
echo "$revision" > "$out/revision"
