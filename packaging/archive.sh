#!/bin/sh
# Build opensourcellmrouter for one target and archive it for a release.
#
#   packaging/archive.sh [target]
#
# The target is a Rust triple (default: this machine's) and has to be installed
# (rustup target add <target>). Writes
# dist/release/opensourcellmrouter-<version>-<target>.tar.gz with the binary,
# README, LICENSE, the example config and the price files. The version is
# Cargo.toml's, which is what `opensourcellmrouter --version` prints. A release
# needs one archive per target the formula names: see
# packaging/homebrew/formula.sh.
set -eu
cd "$(dirname "$0")/.."

target=${1:-$(rustc -vV | sed -n 's/^host: //p')}
version=$(cargo pkgid | sed 's/.*[#@]//')
name=opensourcellmrouter-$version-$target

cargo build --release --locked --target "$target"
rm -rf "dist/release/$name"
mkdir -p "dist/release/$name"
cp "target/$target/release/opensourcellmrouter" README.md LICENSE config.example.toml \
	anthropic-prices.json openai-prices.json gemini-prices.json "dist/release/$name/"
COPYFILE_DISABLE=1 tar -C dist/release -czf "dist/release/$name.tar.gz" "$name"
rm -r "dist/release/$name"
echo "dist/release/$name.tar.gz"
