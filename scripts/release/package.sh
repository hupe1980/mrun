#!/usr/bin/env bash
# Packages a release tarball (data model ReleaseArtifact):
#   mrun-X.Y.Z/{bin/mrun, LICENSE-MIT, LICENSE-APACHE, NOTICE,
#               completions/{mrun.bash, _mrun, mrun.fish}}
# plus its .sha256. Usage: scripts/release/package.sh <version> <platform> <target-dir> <out-dir>
#
# <platform> is macos-arm64, linux-x86_64 or linux-aarch64 (`uname -m`). The Linux names carry no
# version, so releases/latest/download/ has one address for each. The binary contains the engine's
# kernels, so nothing else ships next to it.
set -euo pipefail

version="$1"
platform="$2"
target_dir="$3"   # e.g. target/aarch64-apple-darwin/release
out_dir="$4"
case "${platform}" in
  macos-arm64) archive="mrun-${version}-macos-arm64.tar.gz" ;;
  linux-x86_64 | linux-aarch64) archive="mrun-${platform}.tar.gz" ;;
  *) echo "package: unknown platform ${platform}" >&2; exit 1 ;;
esac

name="mrun-${version}"
stage="$(mktemp -d)/${name}"
mkdir -p "${stage}/bin" "${stage}/completions" "${out_dir}"

cp "${target_dir}/mrun" "${stage}/bin/mrun"
cp LICENSE-MIT LICENSE-APACHE NOTICE "${stage}/"

"${stage}/bin/mrun" completions bash > "${stage}/completions/mrun.bash"
"${stage}/bin/mrun" completions zsh > "${stage}/completions/_mrun"
"${stage}/bin/mrun" completions fish > "${stage}/completions/mrun.fish"

tarball="${out_dir}/${archive}"
# No extended attributes (macOS tags every file with com.apple.provenance, which bsdtar would
# archive and restore on the user's Mac), no AppleDouble `._` files, and root:wheel as the owner
# instead of the build user (local release dry run).
if tar --version 2>/dev/null | grep -q bsdtar; then
  owner=(--no-xattrs --no-mac-metadata --uid 0 --gid 0 --uname root --gname wheel)
else
  owner=(--no-xattrs --owner 0 --group 0)
fi
COPYFILE_DISABLE=1 tar "${owner[@]}" -C "$(dirname "${stage}")" -czf "${tarball}" "${name}"
(cd "${out_dir}" && shasum -a 256 "${archive}" > "${archive}.sha256")
echo "${tarball}"
