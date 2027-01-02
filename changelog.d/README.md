# Changelog entry files

A pull request with a user- or developer-visible change adds **one file here**
instead of editing `CHANGELOG.md`, so open pull requests do not conflict with
each other. `python scripts/release.py <version>` moves the entries into
`CHANGELOG.md` and deletes the files.

**Name:** `<issue-or-pr-number>-<short-slug>.md` (lowercase letters, digits and hyphens).

**Content:** the first line is `section: <name>`, where `<name>` is `Added`,
`Changed`, `Fixed`, `Removed`, `Security` or `Documentation`. The rest is the
entry as it should appear in the changelog: one or more `- ` bullets, with
continuation lines indented. No headings. Mark a breaking change in the text
(`**Breaking:** ...`).

Example, `123-torcs-brake.md`:

```markdown
section: Fixed

- TORCS: the brake now brakes. It was sent as negative throttle, which
  `gym_torcs` clips to 0.
```

```bash
python scripts/release.py --check-entries       # validate the files
python scripts/release.py --preview-unreleased  # print what [Unreleased] would contain
```
