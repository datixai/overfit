# Contributing

Thanks for helping Overfit catch more leaks.

## Add a leak it misses
1. Add a case function to `benchmark/make_cases.py`: synthetic data only (seeded numpy), a `train.py` that shows the mistake, and `truth.json` with the expected verdict, the expected check ids, the reported score and the honest score after the fix.
2. Run `python benchmark/make_cases.py` and `python benchmark/run_benchmark.py`. Your case should fail.
3. Teach `skills/overfit/scripts/overfit_scan.py` to catch it, or, if it needs judgment, add it to `skills/overfit/references/leaks.md` and the checklist in `SKILL.md`.
4. Add a unit test in `tests/test_scan.py`. All tests and all benchmark cases must pass.

## Rules
- The scanner stays read-only, offline, and needs only pandas and numpy.
- No real personal or company data anywhere in the repo.
- Keep `AGENTS.md` and the rule files in `.cursor`, `.windsurf`, `.clinerules` and `.github` in sync with `SKILL.md`.
