#!/usr/bin/env bash
# Tests of the release tooling: the archive layout and checksum, and the
# Homebrew formula rendered for the three archives.
# Usage: scripts/release/test.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
# package.sh with a stand-in binary: the tarball's layout, its checksum,
# and no extended attributes or AppleDouble entries.
mkdir -p "${work}/target"
cat > "${work}/target/mrun" <<'STUB'
#!/bin/sh
echo "completions for $2"
STUB
chmod +x "${work}/target/mrun"
tarball="$(scripts/release/package.sh 9.9.9 macos-arm64 "${work}/target" "${work}/out")"
[[ "${tarball}" == "${work}/out/mrun-9.9.9-macos-arm64.tar.gz" ]]
tar -tzf "${tarball}" | LC_ALL=C sort > "${work}/entries.txt"
diff -u - "${work}/entries.txt" <<'LIST'
mrun-9.9.9/
mrun-9.9.9/LICENSE-APACHE
mrun-9.9.9/LICENSE-MIT
mrun-9.9.9/NOTICE
mrun-9.9.9/bin/
mrun-9.9.9/bin/mrun
mrun-9.9.9/completions/
mrun-9.9.9/completions/_mrun
mrun-9.9.9/completions/mrun.bash
mrun-9.9.9/completions/mrun.fish
LIST
if gzip -dc "${tarball}" | LC_ALL=C grep -aq 'xattr\.'; then
  echo "FAIL: the tarball carries extended attributes" >&2
  exit 1
fi
linux="$(scripts/release/package.sh 9.9.9 linux-aarch64 "${work}/target" "${work}/out")"
[[ "${linux}" == "${work}/out/mrun-linux-aarch64.tar.gz" ]]
tar -tzf "${linux}" | LC_ALL=C sort | diff -u "${work}/entries.txt" -
(cd "${work}/out" && cat ./*.sha256 | shasum -a 256 -c - > /dev/null)
# The command of the install guide puts the program, and nothing else, in place.
mkdir "${work}/local"
tar -xzf "${linux}" -C "${work}/local" --strip-components 1 mrun-9.9.9/bin/mrun
[[ "$(find "${work}/local" -type f)" == "${work}/local/bin/mrun" ]]
if scripts/release/package.sh 9.9.9 windows "${work}/target" "${work}/out" 2> /dev/null; then
  echo "FAIL: an unknown platform was packaged" >&2
  exit 1
fi
echo "package.sh: ok"

ruby packaging/homebrew/formula_test.rb
