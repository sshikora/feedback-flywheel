# 0024: The cycle runs on Modal, once a day

**Status:** Accepted, 2026-12-25. Deployed on 2026-12-26, and it runs every day.

**Context.** `0023` built `flywheel cycle` and Seth chose to run it on a Modal schedule. Until now the pipeline's data lived on a laptop, and the app's votes reached it as a file exported by hand. A loop that depends on a laptop being awake, and on someone exporting a table, is not automated.

**Decision.**

- **Where it runs.** A Modal app, `flywheel-cycle`, runs a pass of the cycle at 06:00 UTC each day, with spending allowed inside the monthly budget. That is 14:00 in the Philippines, after a morning of votes.
- **The data.** A private Modal volume, `flywheel-data`, holds what `data/` holds on a laptop, except downloaded weights. That covers the scrubbed events, snapshots, the registry, runs, ratings, the cycle's state and its ledger. `flywheel remote seed` copies it there once, and from then on the volume is the source of truth. Nothing it holds reaches GitHub.
- **Reading votes.** Each pass scans the comparisons table with an AWS key that may only call `dynamodb:Scan` on that one table. The scan's filter asks only for voted comparisons into Cebuano, so other languages and unvoted comparisons never leave AWS. The raw scan is written to the container's own disk and deleted once the importer has scrubbed it. Votes cast before `training_from` are loaded but never cleared for training (`0023`).
- **One writer at a time.** Every task that changes the data, whether a pass of the cycle or an audit, runs in one function with at most one container. The scheduled run and an audit queue behind each other and can't write at once. Status only reads.
- **Keys.**
  - `flywheel-cycle` holds Together's key and the judge's key.
  - `flywheel-reader` holds the AWS key, its region and the table name.
  - `flywheel-serve` already holds the live endpoint's key, and a pass now reads it from there, so it can never make a new one and lock the app out.
  - Evaluation and deploying the live endpoint use the job's own Modal identity, so no Modal token is stored. A test on 2026-12-25 confirmed that a Modal function can deploy and stop another app.
  - `deploy/cycle-setup.sh` makes the reader, its key and both secrets. It never prints a key.
- **The audit by hand.**
  - `flywheel remote status` shows the live version, the stage, this month's spending and the recent log.
  - `flywheel remote sheet <name>` fetches the blind sheet for the speaker. Its key stays on the volume.
  - `flywheel remote audit <name> <scored.csv>` imports the scored sheet on Modal and decides, rolling back on a failure.

**First run, 2026-12-26.** Seth ran the setup script, the volume was seeded with 61 files (41 MB), and the schedule was deployed. A pass on Modal without spending scanned the table and rebuilt the same snapshot the live model trained on. It found 0 votes into Cebuano, and nothing to do. To make sure the filter was not missing votes, a count-only scan (no text returned) found that the table held 10 comparisons. One was voted, into another language, and 3 were unvoted ones into Cebuano, which expire after an hour. The loop is waiting on traffic, not on the pipeline.

**Cost.** A pass with nothing to do runs one small CPU container for a minute or two, a few cents a month. Training and evaluation cost what they did by hand, inside the $25 monthly budget. Each GPU call keeps its own timeout.

**Alternatives considered.**

- **GitHub Actions on a schedule.** It would need the data in the repository or an artifact store, and user data must stay off GitHub.
- **The app's AWS account,** with ECS scheduled tasks. The evaluation and serving already run on Modal, so this would add a second place for keys and logs.
- **DynamoDB Streams into a queue.** It gives fresher votes, but a daily pass doesn't need them, and it costs more to run.

**Limits.**

- No message arrives when an audit sheet is ready. `flywheel remote status` says so, and a failed pass shows in Modal's dashboard.
- The scan reads the whole table each day. That is cheap at today's size, but it grows with the table. An index on voted comparisons or an incremental scan would fix it.
- A pass that dies partway, such as from a lost GPU call, stops and is picked up by the next day's pass, as `0023` designed.
