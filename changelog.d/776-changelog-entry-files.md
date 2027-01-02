section: Changed

- Changelog entries are now one file per change in `changelog.d/`, so open pull requests no longer
  conflict in `CHANGELOG.md` (#776). `scripts/release.py` gathers the files into the release section
  and deletes them; `--preview-unreleased` prints the result without writing, and `--check-entries`
  (also a pre-commit hook) validates them. Direct edits of `CHANGELOG.md` are still accepted.
