# Overfit (Datix AI)

Context file for Claude on any PC. Read this first. Update "Status", "Next steps" and the "Progress log" at the end of every work session.

## What the project is
An open-source agent skill by Datix AI for Claude Code, Codex, Cursor, Gemini and other coding agents. It finds out why a machine learning score is too good to be true (data leakage), gives a verdict (TRUSTWORTHY, SUSPECT, LEAKING), the exact line or column, the fix and the honest score. Public repo `datixai/overfit`. Goal: show Datix AI engineering quality and bring visitors to datixai.com.

## Status (2026-11-29)
- Done: skill, scanner (data and code checks), 13-case synthetic benchmark (11/11 leaks caught, 0/2 false alarms), 21 unit tests, README with Datix AI branding, rule files for 6 agents, CI. Live agent test passed after adding the target-encoding check it found. Liftoff score 100/100.
- In progress: none. Live on GitHub with green CI, topics, description and datixai.com homepage set; Liftoff score 100/100 online.
- Waiting on: none.

## Key decisions
1. The scanner needs only pandas and numpy, is read-only and offline. scikit-learn and matplotlib are dev-only (benchmark and images).
2. All benchmark data is synthetic and seeded; reported and honest scores are measured, never typed in.
3. Single source of truth is `skills/overfit/SKILL.md`; `AGENTS.md` is the compact version and the rule files copy it.
4. Time and group checks are hard checks only with `--time` / `--group`; auto-detected ones are notes, to avoid false alarms.

## Folder structure
```
skills/overfit/          SKILL.md, scripts/overfit_scan.py, references/leaks.md
benchmark/               make_cases.py, run_benchmark.py, cases/, RESULTS.md, results.json
tests/                   test_scan.py (unittest)
scripts/make_images.py   README images from benchmark results
assets/                  hero.png, verdict.png, Datix AI logo (light and dark)
.claude-plugin/          plugin.json, marketplace.json
AGENTS.md + .cursor, .windsurf, .clinerules, .github/copilot-instructions.md, gemini-extension.json
```

## How to set up and run
- `pip install -r requirements-dev.txt`
- Tests: `python -m unittest discover -s tests`
- Benchmark: `python benchmark/make_cases.py` then `python benchmark/run_benchmark.py`
- Images: `python scripts/make_images.py` (set `OVERFIT_FONTS` to a folder of Inter fonts for the branded look)
- Launch check: `python ../Liftoff/skills/liftoff/scripts/liftoff_audit.py . --github datixai/overfit`

## Known problems / risks
- Scanner cannot see: lag features that peek, labels built with future data, leaky joins, early stopping on test. The skill tells the agent to check these by reading.
- Claude Code plugin install was not tested with the `claude` CLI on this PC (not installed here).

## Next steps
1. Social preview image in GitHub settings (Settings, Social preview; use assets/hero.png).
2. Launch post with the hero image.
3. Turn every reported miss into a benchmark case.

## Rules for this project
- No em or en dashes anywhere.
- No real personal or client data; synthetic data only.
- Keep this project's files only in this folder.
- Git: commit as the local identity, no Claude attribution, ask before every push.

## Progress log
- 2026-11-29: Built and tested v1.0.0. Benchmark 13/13, tests 21/21. Live agent test found a missed target-encoding leak; added check, benchmark case 13 and SKILL.md guidance. Datix AI logo and datixai.com links added.
- 2026-11-29: Pushed to GitHub (datixai/overfit). CI fixed for the runner (Python 3.10+). Topics, description and homepage set.
