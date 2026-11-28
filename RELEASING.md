# Releasing mrun

Release from a commit on `main` with passing CI. The [release workflow](.github/workflows/release.yml) publishes when a version tag is pushed.

1. Review the changes under `## [Unreleased]` in [CHANGELOG.md](CHANGELOG.md). For a backend change, use the [qualification procedure](CONTRIBUTING.md#client-gate) and review the default model’s results.
2. Set the workspace version and both exact internal dependency versions in `Cargo.toml`. Refresh `Cargo.lock` and set `release` in `site/config.toml` to the new major.minor.
3. Move the changelog entries under `## [X.Y.Z] - YYYY-MM-DD`. Keep an empty `Unreleased` section and update the comparison links. Merge and wait for CI on that commit.
4. Tag the verified commit with `git tag vX.Y.Z <commit>` and push with `git push origin vX.Y.Z`. Follow the workflow through the Homebrew smoke tests.

The workflow checks the tag, changelog, site version and CI result. It builds and signs the macOS arm64 binary for macOS 15 or later, smoke-tests its precompiled Metal kernels and packages the archive. It also builds and smoke-tests the x86_64 Linux cloud agent. The workflow attests both artifacts and publishes them with their checksums.

After the GitHub release, separate jobs publish the three crates and update the Homebrew tap. Trusted Publishing uploads `mrun-engine`, `mrun-runpod` and `mrun` in dependency order. The smoke tests install the formula on macOS 15 and 26. Tags ending in `-rc.N` publish GitHub prereleases only.

## Verify distribution

- Check the GitHub assets and checksums, all three crate versions and the tap formula.
- On a clean macOS account, run `brew install hupe1980/tap/mrun`, `mrun --version` and `mrun launch claude-code`. Record the three clean-account runs. The Homebrew install should launch without a Gatekeeper prompt.
- Browser downloads of the ad-hoc signed tarball may require `xattr -d com.apple.quarantine` on the unpacked files.
