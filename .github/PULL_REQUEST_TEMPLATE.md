<!--
One template for all PRs.
Keep only the section(s) that apply to this PR and delete the rest.
Replace <issue> in the "Closes" line below with the issue number this PR resolves.
-->

Closes #<issue>

## Summary

<!-- 1–3 bullets on what changed and why -->

-
-

## Related issues

<!-- The issue this PR closes goes in the "Closes #<issue>" line at the top.
     Add any *additional* related issues here, e.g. "Refs #456". -->

## Validation

<!-- Commands or manual checks you ran -->

```bash
PYTHONPATH=. poetry run python -m pytest tests/ \
    --ignore=tests/integration/
```

## Bug fix details (delete this section if not a bug fix)

- Problem:
- Root cause:
- Fix:

## Feature details (delete this section if not a feature)

- User problem:
- Proposed solution:
- Trade-offs / follow-ups:

## Refactor / docs / chore details (delete this section if not applicable)

- What changed:
- Why this is safe:

## Checklist
### Release bump type

<!-- Picks the version tag pushed when this PR merges (the latest tag plus this bump). -->

- [x] Patch (default)
- [ ] Minor
- [ ] Major

### AI usage

- [ ] No AI was used to write this code
- [ ] AI was used to write/generate some or all of this code

**If AI was used:** Please describe which AI tool(s) and model(s) were used (e.g., Claude Opus, ChatGPT, etc.):
<!-- e.g. "Claude Sonnet 4.6 for initial skeleton + types" -->

**Human involvement:**

<!-- Describe what human review/changes happened: validation of AI output, manual edits, testing, etc. -->

## Screenshots / plots (optional)

<!-- For training-loop, reward, or analytics changes: drop in the
     before/after plots from experiments/<...>/results/. -->

## Notes for the reviewer

- [ ] Updated `README.md` if user-visible behaviour, install steps, or CLI flags changed
- [ ] Updated `CLAUDE.md` if architecture, config knobs, or training-loop semantics changed
- [ ] Updated the relevant `games/<name>/README.md` for per-game changes
- [ ] Updated `tests/README.md` if tests were added, removed, or substantially changed (required by the repo's test-suite contract)
- [ ] Added a `changelog.d/<number>-<slug>.md` entry file (see `changelog.d/README.md`) for any user- or developer-visible change (new feature, new config key, breaking change, bug fix, dependency change). Trivial commits — experiment dumps, formatting, no-op refactors — can be skipped.
- [ ] New config keys appear in the relevant `config/*.yaml` master file with a sensible default
- [ ] Scope is limited to this issue/PR
- [ ] Tests updated where needed
- [ ] Docs updated where needed
- [ ] No secrets, large binaries, or experiment outputs committed
