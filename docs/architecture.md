# Architecture

Feedback Flywheel runs across four places:

- **The translation app on AWS**, where people vote.
- **Modal**, where the daily cycle, evaluation and the live model run.
- **Together AI**, where models are trained.
- **The Anthropic API**, which judges translations blind.

The repository holds code, configs and decisions, never user data.

## The system

```mermaid
flowchart TB
    subgraph aws["AWS: translate.moretosay.org"]
        direction LR
        user(["People comparing translations"]) -- "compare, vote" --> app["App: Next.js and Express on ECS"]
        app -- "store voted comparisons" --> table[("DynamoDB: comparisons and votes")]
    end

    subgraph modal["Modal"]
        cron["flywheel-cycle: daily pass at 06:00 UTC"]
        volume[("flywheel-data volume: events, snapshots, registry, runs, ratings, ledger")]
        evalgpu["flywheel-eval: vLLM batch on an L4"]
        serve["flywheel-serve: one endpoint for every live language, GPU snapshot, scales to zero; a CPU route lists the languages"]
        weights[("flywheel-weights volume")]
        cron <--> volume
        cron -- "eval sets" --> evalgpu
        cron -- "deploy or roll back" --> serve
        evalgpu <--> weights
        serve --- weights
    end

    subgraph outside["Outside services and people"]
        direction LR
        together["Together AI: LoRA fine-tuning"]
        judge["Anthropic API: blind judge"]
        speaker(["Native speaker"])
    end

    table -- "scan-only key: Cebuano votes" --> cron
    app -- "free comparisons into a live language" --> serve
    cron -- "scrubbed training file" --> together
    together -- "merged weights and adapters" --> evalgpu
    cron -- "answer pairs" --> judge
    cron <-. "audit sheet and scores" .-> speaker
```

Solid lines run without anyone. The dotted line goes through a person, with `flywheel remote sheet` and `flywheel remote audit`.

- **The app** reaches `flywheel-serve` behind Modal's proxy auth, only for free comparisons into a language that is live. It reads which languages are live from the endpoint's list route, which runs on a CPU and never wakes the GPU. One live language is served as its merged model; from the second, each is an adapter on the shared base (`0022`, `0025`).
- **The scan** reads only voted comparisons into Cebuano.
- **The training file** is deleted from Together when its job ends.
- **Merged weights** come back through a short-lived signed link.
- **The judge** sees each pair of answers in both orders.

## One version, from votes to live

Each daily pass moves the loop forward as far as it can, saves its stage, and stops when it has to wait (`decisions/0023`).

```mermaid
sequenceDiagram
    participant D as DynamoDB
    participant C as flywheel-cycle
    participant T as Together
    participant E as flywheel-eval
    participant J as Judge
    participant S as flywheel-serve
    participant P as Speaker

    C->>D: scan voted comparisons into Cebuano
    C->>C: scrub, curate, build a hashed snapshot
    Note over C: 200 new trainable votes, and price + $3 fits the month's budget?
    C->>C: write the run, eval and guard configs once, and hash the run config
    C->>T: upload the training file, start the job
    Note over C,T: later passes find it still training, and stop
    T-->>C: job completed, training file deleted
    C->>E: translate FLORES devtest and dev with the new and live versions
    C->>J: blind pairwise judgments
    C->>C: gate: chrF++ higher beyond the 95% CI, judge 55% or more, guard set not lower beyond its CI
    C->>S: deploy the new version, and the registry retires the old one
    C-->>P: audit sheet: 50 sentences, both versions, blind
    P-->>C: scored sheet
    alt adequacy and fluency hold up
        C->>C: hold: audit passed
    else either falls beyond its 95% interval
        C->>S: roll back to the version it replaced
    end
```

## Model statuses

```mermaid
stateDiagram-v2
    [*] --> candidate: training finished
    candidate --> challenger: passed the gate, goes live
    candidate --> candidate: failed the gate, held with its evidence
    challenger --> retired: replaced by the next version
    challenger --> retired: failed its audit
    retired --> challenger: restored by a rollback
```

- **The registry** (`flywheel/registry`) is SQLite on the data volume. Every change records its reason and evidence.
- **One live version.** Only one version is live at a time, and `live()` names the version the next candidate must beat.
- **Champion** is reserved for a version whose live votes reach a count and win rate set before it went live (PLAN section 8). At today's traffic nothing reaches it, so replacing a version depends on the gate.
- **Rollback** is the one move back to an earlier status (`decisions/0023`).

## Where data and keys live

| Place | Holds | Keys it has |
|---|---|---|
| The repository | Code, configs, decisions, schemas, test fixtures | None |
| DynamoDB, in the app's AWS account | Comparisons. Unvoted ones expire after an hour. | The app's own role |
| `flywheel-data` Modal volume | Scrubbed events, snapshots, the registry, eval runs, ratings, the cycle's state and spending ledger | None. Volumes are private to the workspace. |
| `flywheel-cycle` Modal app | Nothing between runs. The raw scan stays on its disk and is deleted after the importer scrubs it. | `flywheel-cycle` (Together, Anthropic), `flywheel-reader` (an AWS key that may only `dynamodb:Scan` the comparisons table), `flywheel-serve` (the endpoint's key) |
| Together AI | One training file per run, deleted when the job finishes | None |
| `flywheel-serve` Modal app | Each language's live version (merged weights, or adapters on the shared base) and its memory snapshot | `flywheel-serve` |
| The app's Secrets Manager | The endpoint's URL, key and Modal proxy token | The app's task role |

Votes into Cebuano may train only if they were cast after the privacy page named Together AI, at 07:03 UTC on 2026-12-25 (`decisions/0009`, `decisions/0023`).

## Costs, and what caps them

| Step | Cap |
|---|---|
| A daily pass with nothing to do | One small CPU container for a minute or two |
| Training | Together's estimate must be under the run config's `max_cost_usd` ($15). It must also leave $3 of the month's $25 for evaluation. |
| Evaluation | Each GPU call stops at 30 minutes, and the eval config's `max_cost_usd` ($2) is checked before each model. |
| The judge | It runs on the Batch API at half price. It is counted in the $3 set aside for each run's evaluation. |
| Live serving | Scales to zero after 3 minutes idle. The app allows 50 house-model comparisons a day. |

Every paid step shows its price first and refuses to pass its limit. The cycle spends only when run with `--yes`, which the schedule passes, and records each spend in the ledger.

## Code map

| Package | Role |
|---|---|
| `flywheel/schema` | Pydantic records and the JSON Schema exported from them |
| `flywheel/ingest` | Loads FLORES, OPUS corpora, teacher translations and the app's comparisons into feedback events |
| `flywheel/scrub.py`, `flywheel/curate` | PII and secret scrubbing, dedupe, quality filters, protection against eval leakage |
| `flywheel/datasets` | SFT and DPO builders, snapshots named by their hash, data cards |
| `flywheel/train` | Run configs, Together jobs, training-file deletion |
| `flywheel/evals` | chrF++ with bootstrap CIs, the blind judge, human rating sheets, reports, the Modal GPU host |
| `flywheel/promote` | The pre-registered gate |
| `flywheel/registry` | Model records, status history, model cards |
| `flywheel/serve` | The live endpoint for every language, its list of live languages, and the cold-start and smoke tests |
| `flywheel/cycle` | The loop's stages and rules, the budget ledger, the DynamoDB scan, the Modal schedule |
| `flywheel/cli.py` | Every command, from `ingest` to `remote` |
