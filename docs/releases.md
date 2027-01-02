# Versioning & releases

Moved from `CLAUDE.md` (#539).

## Versioning & releases

`gamer-ai` does not (yet) ship to PyPI, but it has a version number so
runs can be traced back to a known code state.

**Source of truth.** The latest `vX.Y.Z` git tag. `framework/version.py`
reads it at runtime (highest plain `vX.Y.Z` tag merged into HEAD; pre-release tags such as `v1.0.0-rc1` are ignored).
`pyproject.toml` carries the placeholder `0.0.0` that nothing reads. Without a
usable tag (source archive, no git, a shallow clone that lacks the tag, or no
tag yet) it falls back to `FALLBACK_VERSION` in `framework/version.py`, which
`scripts/release.py` refreshes in the release PR. Use `fetch-depth: 0` (or
`git fetch --tags --unshallow`) for an exact version in CI.

**Tagging.** On every merge to `main`, `.github/workflows/auto-version-bump.yml`
pushes an annotated tag on the merge commit: the latest tag plus the PR
template's Patch (default) / Minor / Major checkbox. It commits nothing, so
`main` can be protected by a ruleset. It does nothing until the first tag
exists (create it once by hand).

**Runtime resolution.** `framework.version.code_version()` returns:

```
<version>+g<sha7>            # clean working tree
<version>+g<sha7>.dirty      # uncommitted changes
<version>                    # not in a git repo
```

`main.py` and `grid_search.py` log this at startup, and the value is
persisted in every run's `experiment_data.json` (`code_version` field)
and surfaced in the analytics summary table. Print the current value
without running anything via:

```bash
python main.py --version
```

Use the recorded `code_version` to check out the exact code that
produced a given run:

```bash
git checkout <sha7>
```

**Release PR.** Changelog entries accumulate as one file per change in
[`changelog.d/`](../changelog.d/README.md) (older ones, and any added directly,
under `## [Unreleased]`). To preview what is unreleased:

```bash
python scripts/release.py --preview-unreleased
```

To release them, on a branch:

```bash
python scripts/release.py 0.2.0
```

The script updates `FALLBACK_VERSION` and rewrites `CHANGELOG.md` so
`## [Unreleased]` becomes `## [0.2.0] - YYYY-MM-DD`. Each entry file's
bullets go under a `### <section>` heading there (after any already in that
block, ordered by number, then name) and the files are deleted; an invalid file
stops the script before anything is written, as does a
`## [0.2.0]` heading that is already there. It commits and tags nothing;
commit it, deletions included, and open a PR. When it merges, the workflow sees the new
top changelog heading is ahead of the latest tag and matches `FALLBACK_VERSION`, and tags exactly `v0.2.0`.

Version numbers follow [SemVer](https://semver.org/): bump **patch**
for bug fixes, **minor** for backward-compatible features, **major**
for breaking changes to configs, weight-file format, or experiment
data on disk.
