<p align="center">
  <a href="https://datixai.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/datix-ai-logo-dark.png">
      <img src="assets/datix-ai-logo.png" width="260" alt="Datix AI">
    </picture>
  </a>
</p>

<h1 align="center">Overfit</h1>

<p align="center">
  <strong>Your model's 99% is lying. Overfit finds out why.</strong><br>
  A skill for Claude Code, Codex, Cursor, Gemini and other coding agents that catches data leakage before your score meets production.<br>
  <sub>Open source by <a href="https://datixai.com">Datix AI</a></sub>
</p>

<p align="center">
  <a href="https://github.com/datixai/overfit/actions/workflows/test.yml"><img src="https://img.shields.io/github/actions/workflow/status/datixai/overfit/test.yml?style=flat-square&label=tests&color=111111" alt="Tests"></a>
  <img src="https://img.shields.io/badge/benchmark-11%2F11%20leaks%20caught-111111?style=flat-square" alt="11 of 11 leaks caught">
  <img src="https://img.shields.io/badge/false%20alarms-0%2F2-111111?style=flat-square" alt="0 false alarms">
  <img src="https://img.shields.io/badge/works%20with-Claude%20Code%20%C2%B7%20Codex%20%C2%B7%20Cursor%20%C2%B7%20Gemini-111111?style=flat-square" alt="Works with Claude Code, Codex, Cursor, Gemini">
  <img src="https://img.shields.io/github/license/datixai/overfit?style=flat-square&color=111111" alt="MIT license">
</p>

<p align="center">
  <img src="assets/hero.png" width="880" alt="Ten leaky demo projects. Reported score in red, honest score after the fix in green. Oversampling before the split: F1 0.96 reported, 0.23 honest. Random split on a forecast: R squared 0.75 reported, 0.30 honest. Model fitted on the test set: accuracy 1.00 reported, 0.69 honest.">
</p>

---

You trained a model. It scores 0.97. You are about to tell your team, your client or a journal.

Overfit is the reviewer who asks "how did you make that number?" before anyone else does. It reads your data and your training code, finds the leak, points at the exact column or line, and tells you the score you will actually get in production.

## Numbers

Eleven synthetic ML projects with one planted leak each, plus two clean projects to catch false alarms. Every number below is produced by `python benchmark/run_benchmark.py`; rebuild the cases with `python benchmark/make_cases.py`.

**11/11 leaks caught. 0/2 false alarms. 13/13 cases pass.**

| Leak | Metric | Reported | Honest | Overfit says |
|---|---|---:|---:|---|
| An export ran twice: the same rows sit in train and test | accuracy | 0.860 | 0.718 | LEAKING |
| A column recorded after the customer already left | accuracy | 0.971 | 0.686 | LEAKING |
| House prices with `price_per_sqft` as a feature | R squared | 0.997 | 0.932 | LEAKING |
| Forecast tested on days that sit between training days | R squared | 0.754 | 0.304 | LEAKING |
| Same patients in train and test, 8 visits each | accuracy | 0.722 | 0.580 | LEAKING |
| Feature selection on all rows of pure noise | accuracy | 0.760 | 0.580 | LEAKING |
| Rare churn, oversampled before the split | F1 | 0.959 | 0.226 | LEAKING |
| Scaler and mean imputation fitted on all rows | accuracy | 0.732 | 0.732 | SUSPECT |
| 300 feature sets tried, the best test score kept | accuracy | 0.710 | 0.623 | LEAKING |
| A copy-paste slip: the model is trained on the test set | accuracy | 1.000 | 0.687 | LEAKING |
| City default rate computed from all labels before the split | accuracy | 0.794 | 0.757 | LEAKING |
| Clean churn model, split done right | accuracy | 0.699 | 0.699 | TRUSTWORTHY |
| Clean sales forecast, split by date | R squared | 0.572 | 0.572 | TRUSTWORTHY |

*Reported* is what the leaky project prints. *Honest* is the same model after the fix Overfit suggests. The scaler case barely moves the score here, which is exactly why Overfit calls it SUSPECT and not LEAKING: it is still wrong, and it bites harder on small or shifting data. Full table and method: [benchmark/RESULTS.md](benchmark/RESULTS.md).

The last leak came from testing the skill on a project it had never seen. The agent found it by reading the code, as the skill tells it to, but the scanner alone missed it. So it became case 13 and a new scanner check. Every miss we find goes the same way.

## What you get

<p align="center">
  <img src="assets/verdict.png" width="880" alt="Overfit output on a churn project: verdict LEAKING. Finding 1, HIGH: retention_offer_sent alone predicts churned, lift 0.91. Finding 2, LOW: train rows dated after the first test row. Then what was checked and what was not.">
</p>

A verdict (**TRUSTWORTHY**, **SUSPECT** or **LEAKING**), every finding with its column or `file:line`, why it leaks in plain words, the fix, and two lists that most tools leave out: what was checked and what was not.

## Install

**Claude Code**, as two separate prompts:

```
/plugin marketplace add datixai/overfit
```
```
/plugin install overfit@overfit
```

Or from a terminal: `claude plugin marketplace add datixai/overfit` then `claude plugin install overfit@overfit`. Start a new session afterwards.

**Codex, Antigravity, Gemini CLI and other agents that read skill folders:**

```bash
git clone https://github.com/datixai/overfit
mkdir -p ~/.agents/skills && cp -r overfit/skills/overfit ~/.agents/skills/
```

**Cursor, Windsurf, Cline, GitHub Copilot:** copy the matching rules file into your project: [`.cursor/rules/overfit.mdc`](.cursor/rules/overfit.mdc), [`.windsurf/rules/overfit.md`](.windsurf/rules/overfit.md), [`.clinerules/overfit.md`](.clinerules/overfit.md), [`.github/copilot-instructions.md`](.github/copilot-instructions.md). Any other agent: [`AGENTS.md`](AGENTS.md).

The scanner needs Python 3.10+ with pandas and numpy (`pip install -r requirements.txt`). It never trains a model, never changes a file and never uses the network.

## Use

Ask in your own words, or type `/overfit` in Claude Code:

```
/overfit is this 97% real?
/overfit review notebooks/churn.ipynb before I send it to the client
/overfit check train.csv and test.csv, target is readmitted, one patient has many visits
```

Or run the scanner yourself, for example in CI:

```bash
python skills/overfit/scripts/overfit_scan.py --train train.csv --test test.csv --target churned --code train.py
python skills/overfit/scripts/overfit_scan.py --train train.csv --test test.csv --target sales --time date --code src/
python skills/overfit/scripts/overfit_scan.py --data data.csv --target label --code notebook.ipynb --json
```

Exit code 0 is TRUSTWORTHY, 1 is SUSPECT, 2 is LEAKING, so `|| exit 1` turns it into a gate.

## How it works

| Step | What happens | Who does it |
|---|---|---|
| 1. Four facts | Target, split line, metric line, and the prediction moment: what is known when the model is used | The agent, by reading your code |
| 2. Data checks | Duplicate rows across the split, single columns that predict the target, a target rebuilt from two columns, training rows from the future, entities on both sides | `overfit_scan.py` (pandas, numpy) |
| 3. Code checks | Preprocessing, feature selection or oversampling before the split, imputing with full-data stats, anything fitted on test, picking the best model by test score, random splits on time data | `overfit_scan.py` (Python AST, no execution) |
| 4. Blind spots | Leaky group statistics, lag features that peek, labels built with future data, leaky joins, early stopping on test, ids that encode the label | The agent, guided by [`references/leaks.md`](skills/overfit/references/leaks.md) |
| 5. Honest score | With your OK: the smallest fix on a copy, your own training command rerun, both numbers side by side | The agent |

Severity is about the score, not code style. HIGH means the number cannot be trusted, MEDIUM means it is probably a little optimistic, LOW is a note.

## FAQ

**Does it need my data to leave my machine?**
No. Everything runs locally. The scanner makes no network calls.

**Will it rewrite my notebook?**
Not unless you say yes. By default it only reads and reports.

**My model really is that good. Will Overfit argue?**
It will ask once, show the evidence, and accept your answer. Sometimes 0.99 is real. Overfit just makes sure you can say why.

**Does it work for deep learning?**
The code and split checks work on any Python training script. The data checks need tabular files (csv, parquet, xlsx). For images or text, the agent checks duplicates and augmentation order by reading the code.

**Why "Overfit"?**
Because the test set is the one thing your model was never supposed to see.

## Contributing

Found a leak Overfit misses? That is the best kind of issue. Add a case to `benchmark/make_cases.py` with its `truth.json`, make it fail, then make it pass. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Built by Datix AI

<a href="https://datixai.com">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/datix-ai-logo-dark.png">
    <img src="assets/datix-ai-logo.png" width="200" alt="Datix AI" align="right">
  </picture>
</a>

Overfit is made by [Datix AI](https://datixai.com), an AI and data science company that builds machine learning systems, AI agents and data products that hold up in production.

Want a second pair of eyes on a model before it ships, or an AI system built for your business? Visit **[datixai.com](https://datixai.com)**.

More open-source agent skills from us: [Liftoff](https://github.com/datixai/liftoff) makes any skill repo launch-ready (this one was launched with it). All of them: [github.com/datixai](https://github.com/datixai).

## License

[MIT](LICENSE). All benchmark data is synthetic.

## Star History

<a href="https://www.star-history.com/#datixai/overfit&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=datixai/overfit&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=datixai/overfit&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=datixai/overfit&type=Date" />
 </picture>
</a>
