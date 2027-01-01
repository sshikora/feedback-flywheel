# Feedback Flywheel

An open source pipeline that turns human feedback on model output into better models, and proves each new model is better before it ships.

```mermaid
flowchart LR
    votes["App votes"] --> curate["Scrub and curate"] --> data["Hashed dataset"] --> train["Fine-tune"] --> evaluate["Evaluate blind"] --> gate{"Pre-registered gate"}
    gate -- pass --> live["Live in the app"] --> votes
    gate -- fail --> hold["Held, with evidence"]
    live -- failed audit --> rollback["Roll back"]
```

Translation is the first worked example, using English to Cebuano. [translate.moretosay.org](https://translate.moretosay.org) is the reference deployment: its compare-and-vote feature produces real human preference labels.

## Result

An open 9B model, fine-tuned for about $5, closes more than half the gap to the models the app already runs. Scores are on all 1,012 English sentences of the FLORES-200 devtest set, translated into Cebuano:

| Model | chrF++, 95% CI | Judge prefers it over the untrained model |
|---|---|---|
| Gemini 3.8 Flash, in the app | 61.70 [61.08, 62.33] | |
| DeepSeek V4.1 Flash, in the app and the teacher | 60.24 [59.59, 60.87] | |
| Gemma 4 31B, in the app | 59.72 [59.07, 60.36] | |
| **Qwen3.5 9B, trained on teacher and human pairs** | **54.28 [53.65, 54.92]** | **86% [81%, 90%]** |
| Qwen3.5 9B, trained on human pairs only | 46.10 [45.46, 46.77] | 50%, a tie |
| Qwen3.5 9B, untrained | 45.79 [45.24, 46.39] | |

The trained model passed the full promotion gate and is the challenger ([0019](docs/decisions/0019-promotion-gate.md)). In a blind round, a native speaker scored it 3.41 of 5 for adequacy, against 2.55 for the untrained model and 4.64 for Gemini 3.8 Flash. It is clearly better than where it started, and still well short of the app's best model. Since 2026-12-25 it answers in the app's free English-to-Cebuano comparisons, where its card arrives when its GPU has woken.

### How it got there

- **The goal.** The translation app runs third-party models. The flywheel trains a smaller model the app owns, and improves it from the app's own user votes.
- **The cold start.** Votes are few so far, and none may train until the app's privacy page names the training provider. So DeepSeek V4.1 Flash translated 10,000 public English sentences from Wikinews and Tatoeba. Its terms allow training on its output. Gemini's and Claude's terms do not, so their answers never become training targets ([0017](docs/decisions/0017-synthetic-teacher-pairs.md)).
- **Quality checked by people.** A native Cebuano speaker scored a blind sample of the teacher's pairs at 4.73 of 5, with every hidden check passed. Automatic filters drop the roughly one answer in a thousand that slips into Chinese, stays in English or is cut short.
- **The test set stays clean.** The English text skips the Wikinews articles FLORES was built from, and curation drops any training pair close to a FLORES sentence.
- **Costs are capped.** Every paid step shows its price and refuses to pass a limit. This model cost $0.50 for translations, $4.00 for training and $0.17 on Modal to evaluate, plus the judge's batch API calls.
- **No user data in the repo.** Votes, ratings and rater ids stay out of it, and personal data is scrubbed at ingest.

The baseline behind this, with the native speaker's scores, is in [docs/writeups/m2-baseline.md](docs/writeups/m2-baseline.md).

### How the loop runs now

Since 2026-12-26 nothing waits on a person except the audit. The full picture, with diagrams, is in [docs/architecture.md](docs/architecture.md). How the model went live, how the loop is kept from spending money or using data it shouldn't, and what I would do differently are in [docs/writeups/m6-running-the-loop.md](docs/writeups/m6-running-the-loop.md).

1. **Every morning** a scheduled Modal job scans the app's DynamoDB table with a key that may only scan it. It scrubs and curates the votes, and builds a dataset named by its hash.
2. **Votes decide when to train.** A run starts when 200 votes the live model never saw have cleared curation, and only if Together's price and the evaluation fit the month's $25. The run's config, including its gate, is written and hashed before training.
3. **Evaluation and the gate.** Each new version is evaluated on Modal against the live one, judged blind, and gated on the thresholds set before it trained.
4. **Release and audit.** A pass goes live in the app on the automated checks. A native speaker then scores a blind sheet against the version it replaced, and a failed audit rolls it back.
5. **Every step is resumable.** A pass that finds training still running records that and stops, and the next pass carries on.

## Status

| Stage | State |
|---|---|
| Event schema, JSON Schema export | Done |
| Ingest: JSONL, comparisons export, FLORES-200, human-translated OPUS corpora, teacher translations | Done |
| Curation: PII and secret scrubbing, dedupe, quality scoring, leakage protection | Done |
| Evaluation harness: chrF++, blind judge, human ratings, HTML report | Done |
| Baseline, with a native-speaker round | Done, see [0011](docs/decisions/0011-base-model-checks.md) |
| Datasets: SFT and DPO builders, hashed snapshots, data cards | Done |
| Registry: run configs, status history, model cards | Done |
| Training on Together, evaluation on Modal | Done, two models trained |
| Promotion gate | Built; the first model passed and is the challenger, see [0019](docs/decisions/0019-promotion-gate.md) |
| Serving host and cold-start test | Tested: Modal with GPU snapshots; a cold answer takes about 30 to 40 s, so the app will show the model's card when it arrives, see [0020](docs/decisions/0020-cold-start-test.md) |
| Live in the translation app | Live since 2026-12-25 in free English-to-Cebuano comparisons, see [0021](docs/decisions/0021-house-model-in-the-app.md) |
| Automated loop: train when enough new votes arrive, within a budget | Running daily on Modal since 2026-12-26, with an audit after release and rollback, see [0023](docs/decisions/0023-automated-cycle.md) and [0024](docs/decisions/0024-the-cycle-on-modal.md). It is waiting for the first 200 trainable votes. |

The system as it runs is in [docs/architecture.md](docs/architecture.md), the full design in [PLAN.md](PLAN.md), and the reasoning behind major choices is in [docs/decisions](docs/decisions).

## Try it

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run flywheel ingest flores ceb --split devtest
uv run flywheel ingest flores ceb --split dev
uv run flywheel ingest opus tatoeba ceb    # and translatewiki, bible-uedin
uv run flywheel ingest source wikinews     # English for a teacher to translate; and tatoeba
uv run flywheel ingest teacher wikinews ceb  # DeepSeek translates it; needs DEEPSEEK_API_KEY and --yes
uv run flywheel ingest comparisons tests/fixtures/comparisons_scan.json --training-from 2026-10-27
uv run flywheel curate
uv run flywheel build sft    # and `build dpo`
```

Each language is a file in [configs/languages](configs/languages), read on top of [default.toml](configs/languages/default.toml): its name, its FLORES code, its status, its settings for the loop, and the corpora reviewed for it ([0025](docs/decisions/0025-many-languages.md)). No language code is in the Python. Both FLORES splits are loaded so that curation keeps their text out of training. The OPUS corpora are the ones whose license and origin passed the check in [0015](docs/decisions/0015-public-parallel-text.md), and each data card credits them. Votes may train only if they were cast after the language's `training_from`, or after `--training-from` given for every language. A language whose file sets none, such as one added with `flywheel language add`, may train on votes from an hour after its first version went live, which is what the app's privacy page promises every language but Cebuano. Before then, none may. Output lands in `data/`, which is never committed. `data/curated/report.json` has the counts behind each decision: what was dropped and why, the human versus synthetic share, and vote statistics by model. Each build writes a snapshot to `data/datasets/`, named by the hash of its examples, with a manifest and a data card.

### Evaluate models

These commands show their plan and spend nothing until you add `--yes`. Translation needs `OPENROUTER_API_KEY` and the judge needs `ANTHROPIC_API_KEY`.

```sh
uv run flywheel eval translate --limit 3      # a small test first, then without --limit
uv run flywheel eval judge
uv run flywheel report                        # free, and can be rerun at any time
```

The report is written to `data/runs/`. For human scoring, `flywheel rate export --round m2-a` writes a blind sheet and a separate key, and `flywheel rate import` loads the scores. Repeating `--config` puts several runs on one sheet when they rate the same sentences. `flywheel rate sample` makes the same kind of sheet from training pairs, to check a teacher before training. Raters follow [docs/rating-guide.md](docs/rating-guide.md).

### Train a model

Training needs `TOGETHER_API_KEY` and runs from a checked-in config, such as a copy of [configs/run.example.toml](configs/run.example.toml) that names a built snapshot.

```sh
uv run flywheel train start configs/runs/<name>.toml          # uploads the file and shows the price
uv run flywheel train start configs/runs/<name>.toml --yes    # starts the job, once
uv run flywheel train status <name>                           # registers it as a candidate when done
uv run flywheel train download <name>                         # merged weights, about 19 GB for 9B
```

### Promote a model

The gate uses the thresholds the run config set before training, and decides from stored results without API calls.

```sh
uv run flywheel promote <name> --eval configs/eval.<name>.toml --guard configs/guard.<name>.toml \
  --position configs/eval.baseline.toml
```

A pass makes the model the challenger, and a fail holds it as a candidate. Both are written to the registry with their evidence. While a check has no results yet, nothing is recorded. The challenger report is written to `data/gates/`.

### Run the loop

```sh
uv run flywheel cycle --comparisons <export.json>         # reports what it would do, spends nothing
uv run flywheel cycle --comparisons <export.json> --yes   # trains, evaluates and goes live, inside the budget
uv run flywheel cycle --language ceb                      # one language; by default, every live or onboarding one
uv run flywheel audit decide <name>                        # after the audit sheet comes back scored
```

On Modal it runs once a day against a private data volume, and reads new votes from the app's DynamoDB table with a key that may only scan it ([0024](docs/decisions/0024-the-cycle-on-modal.md)):

```sh
deploy/cycle-setup.sh                         # once: the read-only AWS key and the Modal secrets
uv run flywheel remote seed --yes             # once: copy data/ to the volume, without weights
uv run flywheel remote deploy                 # the daily schedule
uv run flywheel remote status                 # each language's live version and stage, the month's spending
uv run flywheel remote sheet <name>           # the blind audit sheet, if the rater app is down
uv run flywheel remote audit <name> <scored.csv>
```

Native speakers score in the rater app, a small FastAPI service on Modal that scales to zero ([0025](docs/decisions/0025-many-languages.md)). Each rater opens a private link, accepts the terms and scores one row at a time, blind. When a version goes live, the daily job publishes its audit to the app. Once a rater has finished it, the next pass imports the scores and keeps the version or rolls it back. While a language is live, pick rounds stay ready ahead of the speaker: when they have fewer than 10 rows left, the app asks the cycle for the next round, inside a daily budget ([0026](docs/decisions/0026-keeping-speakers.md)). The speaker picks the better of the live version's translation and a rival's, on public sentences the model never trained on, and can write their own. Picks and corrections count toward the language's next run like app votes, so a language can improve with no app traffic. Each round costs at most about $0.43.

```sh
uv run flywheel raters deploy                 # once
uv run flywheel raters invite ceb             # a private link for a new Cebuano rater, shown once
uv run flywheel raters status                 # each round's progress and hidden-check pass rates
```

[configs/cycle.toml](configs/cycle.toml) sets the monthly budget every language shares, and the template for each run's config, which is written and hashed before training. Each language's file sets how many new votes start its run, its cap inside the budget and its gate. Each live language gets its own pass, with its own state, and a model in the registry belongs to one language: promoting or rolling back one language's model never touches another's. Each pass carries on from where the last one stopped. A failed audit rolls back to the version the new one replaced.

### Add a language

```sh
uv run flywheel language add ilo --name Ilocano --flores ilo_Latn          # checks FLORES, shows the cost
uv run flywheel language add ilo --name Ilocano --flores ilo_Latn --yes    # writes configs/languages/ilo.toml
uv run flywheel raters invite ilo                                          # after the merge and remote deploy
```

The new file has the status `onboarding`. Each daily pass moves the language forward as far as it can: FLORES checks, a baseline of the base model against the app's models with a headroom rule, the teacher on the shared English text, then round 1 in the rater app, where a speaker scores the baseline and checks the teacher's pairs. It costs about $3 before any training, inside the shared budget and the language's cap. Once the teacher passes, the language's first version goes through the same cycle as Cebuano's: trained on the teacher's pairs for about $3, evaluated against the base model, gated, and checked by the speaker in round 2 before release. A pass puts it live on the shared endpoint. The only step left to a person is finding the speaker.

### Serve the live languages

```sh
uv run flywheel serve deploy          # lists what is live in each language, and the shape
uv run flywheel serve deploy --yes    # the daily job does this when a version goes live or rolls back
uv run flywheel serve smoke --adapters --yes   # a test copy as adapters: every route once, then stopped
```

One endpoint serves every language's live version under the language's code. While one language is live it serves the merged model, which answers in about half the time. From the second language on, every language is a LoRA adapter on the shared base, on one GPU ([0022](docs/decisions/0022-one-gpu-many-adapters.md)). A small CPU route on the same Modal app lists the live languages, so the app learns about a new one without a code change and without waking the GPU.

Data from before languages were config belongs to Cebuano, and `flywheel migrate --yes` moves it into Cebuano's places once. The job on Modal runs it before every pass, and it does nothing after the first.

## How curation protects the evaluation

- **Votes are not ground truth.** People voted with model names visible, so votes carry brand bias. They are training signal only, and evaluation uses blind methods.
- **Nothing in an eval set reaches training.** Any event whose input or candidate output matches eval text, exactly or as a near-duplicate, is removed from training.
- **Repeat votes are counted, not discarded.** Votes on the same input collapse into one event that records how many independent voters agreed, and whether they disagreed.
- **Nothing sensitive is stored.** Scrubbing runs at ingest. Secrets drop the event, and personal data is redacted everywhere it appears.

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run flywheel schema --check
```

## License

Code is [Apache 2.0](LICENSE). Datasets keep their own licenses: FLORES-200 is CC-BY-SA 4.0, so it is downloaded at runtime and never committed.
