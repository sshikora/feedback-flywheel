# Running the loop: a fine-tuned model in a live product, retraining on its own

A fine-tuned model that only exists in a results table hasn't proved much. This write-up covers the second half of Feedback Flywheel: putting the model into a product people use, and letting the loop that improves it run unattended, without spending money or users' trust by accident.

How the model was made, and why a native Cebuano speaker's blind reviews mattered more than the compute, is in the blog post [Fine-tuning an open model for $5 in compute: what it took](https://moretosay.org/blog/fine-tuning-for-five-dollars/). The results and the promotion gate are in the [case study](https://moretosay.org/case-studies/feedback-flywheel/) and in [0019](../decisions/0019-promotion-gate.md). This piece doesn't repeat them.

## Where it stands

- **Live since 2026-12-25.** `qwen3.5-9b-sft-teacher-1` answers in the free English-to-Cebuano comparisons of [translate.moretosay.org](https://translate.moretosay.org) as AI Translate Cebuano.
- **Retraining on its own since 2026-12-26.** A scheduled job on Modal runs once a day. It trains a new version once 200 votes it can learn from have arrived, gates it, releases it, and asks for a blind audit that can roll it back.
- **Waiting on traffic.** Every pass so far has found 0 votes cleared for training, and spent nothing.

Most of the work between a model passing the gate and the loop running alone was not machine learning.

## Fitting a slow model into a fast product

A request that finds the model asleep takes 30 to 40 seconds. The app gives every other model 12 seconds and returns all the answers together. Paying to keep a GPU awake would have cost more each month than the model did, so the product changed instead ([0021](../decisions/0021-house-model-in-the-app.md)).

The visible part is simple: the other answers appear at once, and the house model's card says it's waking up. The parts that took the thought were underneath it.

- **The model can't leak into the rest of the app.** It is its own model type, outside the type the translator, the translate calls and the daily model health check accept. The compiler, not a code review, keeps it out of places it doesn't belong.
- **Its answer outlives the request.** The comparison returns with the card pending, and the API writes the answer into the stored comparison when it arrives. The browser asks for it, waiting up to 45 seconds a time, under the load balancer's 60-second limit. That works whichever API task ran the model.
- **Votes stay honest.** An answer is never written after a vote, because that vote was cast without it on screen. The flywheel's importer already treated an answer that never arrived as missing, not as a loss, so the training data needed no change.
- **The cost has a ceiling.** Picking English to Cebuano wakes the GPU ahead of time, it stays awake three minutes after each request, and a cap of 50 requests a day, wake-ups included, holds the worst case to about $3.50 a day.

One finding came free with the integration work. The app's prompt for its other models names languages by code ("from en to ceb"), while training and evaluation named them in full. The flywheel's prompt module claimed to match the app and didn't. The house model now gets the prompt it was trained and evaluated on.

The trade is recorded, not hidden: the model's first answer in a visit arrives after the others, so it may collect fewer votes. Its share of answers shown goes into the first results, after 30 days.

## Going live: three faults, none in the model

The go-live plan had six steps. Three things still failed, and none of them affected the app's other models:

1. **A template's placeholder became a URL.** The secrets script copies values exactly as written, and the template kept placeholders and comments on the same lines. The API got a URL of `...` and refused it.
2. **The endpoint answered 401.** Modal's proxy token was scoped to environments and hadn't been allowed in the one the endpoint runs in.
3. **The first start built the snapshot.** It kept a GPU up for about 25 minutes and cost about $0.25.

An earlier finding mattered more. The memory snapshot needs vLLM's sleep and wake routes, and vLLM's API key protects only its `/v1` routes. Anyone with the URL could have put the model to sleep. The live endpoint went behind Modal's proxy authentication, which covers every route, before it served a single user ([0020](../decisions/0020-cold-start-test.md)).

After the fixes, a comparison that found the model asleep returned the other three answers in 4.6 seconds and the house model's at 26. Awake, all four arrived together in 2.4 seconds.

## Consent is a timestamp

The app's votes can train a model only after its privacy page names the training provider, and only votes cast after that change ([0009](../decisions/0009-real-user-text.md), [0023](../decisions/0023-automated-cycle.md)). The page changed when the app's deploy finished, at 07:02 UTC on 2026-12-25. The cycle's config holds `training_from = 2026-12-25T07:03:00Z`, the next minute. Earlier votes are loaded and counted, and never cleared for training. That rule lives in code and config, where a test can check it, not in a promise.

The rest follows the same idea, that data the loop doesn't need never reaches it:

- **The table scan asks for less.** The daily job reads votes with an AWS key that may only scan one table. Its filter asks only for voted comparisons into Cebuano, so other languages and unvoted comparisons never leave AWS.
- **Raw data has a short life.** The scan is written to the container's own disk and deleted once the importer has scrubbed it. Only scrubbed events reach the data volume, and none of it reaches GitHub.
- **The scrubber's limits are public.** It removes emails, phone, card and ID numbers, IP addresses and keys, but not names. The privacy page says so.
- **Training files don't linger.** Together AI states no retention period for uploaded files, so the flywheel deletes each training file once its job has finished.

## Letting it spend money unattended

A scheduled job that can start training runs is a job that can spend money while nobody watches. These rules decide what it may do ([0023](../decisions/0023-automated-cycle.md), [0024](../decisions/0024-the-cycle-on-modal.md)):

- **Nothing paid happens by default.** Without `--yes`, the cycle reports what it would do and sends nothing, not even a training file. Only the scheduled job passes the flag.
- **Training follows data, not the calendar.** A run starts only when 200 more votes have cleared curation than the live version learned from. A calendar would pay for runs with nothing new to learn from.
- **The budget is checked before the spend.** Together's estimate for the run, plus $3 set aside for evaluation and serving setup, must fit what's left of the month's $25, and a single run estimated above $15 is refused. A ledger records what each run spent.
- **The gate is still set in advance.** The cycle writes each run's config, with its thresholds, before training, and the registry stores its hash. Each file is written once, and a rewrite with other settings is refused.
- **One writer at a time.** Every task that changes the data, whether a scheduled pass or an audit, runs in one function with at most one container, so they queue instead of colliding.
- **A failed pass is picked up the next day.** Each stage records where it got to. A pass that finds training still running, or dies partway, stops, and the next pass carries on.
- **Few stored secrets.** Evaluation and redeploying the endpoint use the job's own Modal identity, so no Modal token is stored. The job reads the live endpoint's key from where serving keeps it, so it can never make a new one and lock the app out.

A pass with nothing to do runs one small CPU container for a minute or two, a few cents a month.

**Check the invoice, not your own tracker.** The evaluation code timed its GPU work and priced it. Modal's billing report showed that undercounted, because a container also pays for its start, CPU and memory. The first two evaluations cost $0.17 and $0.15, not $0.13 each. Rates now come from Modal's own billing command, with a measured factor for the overhead, and the published figures were corrected.

## Moving the human check after release

The first version's human round took about ten days, the slowest step in the project. A loop that waits that long before every release is automated only up to the gate. So later versions are released on the automated checks, chrF++, the AI judge and the guard set, and audited after ([0023](../decisions/0023-automated-cycle.md)):

- After each release, the cycle writes a blind sheet of 50 sentences, with the new version and the one it replaced side by side.
- The audit applies the same rule as the check before release: neither adequacy nor fluency may fall beyond its 95% interval.
- A failed audit rolls back. The new version is retired, the one it replaced is restored and redeployed, and both happen in one registry transaction with the evidence. It is the only way a model's status ever moves backwards.

The cost of this choice is that a worse version can stay live for as long as the speaker takes to score it. The daily cap limits how many people see it in that time. The first version kept the check it was registered with, and passed it before release, because changing a gate after seeing a result would weaken it.

## Adding the next language

Serving each language as its own model on its own GPU would make cost grow with every language. The alternative is one copy of the base model with a small LoRA adapter per language, chosen per request ([0022](../decisions/0022-one-gpu-many-adapters.md)).

Per-token hosts were checked first. The one that serves your own adapters did so only on three other base models, with at most three adapters per base, and neither host checked said how long it keeps request text. So the test ran on the same Modal GPU:

| | Result |
|---|---|
| Cebuano adapter against the merged model | chrF++ 52.11 against 52.12, a tie |
| Switching between adapters | no measurable cost |
| Warm answer through an adapter | 7.1 s median, against 3.8 s merged |

Quality held, and switching was free. Answers through an adapter take about twice as long, which still fits a card that arrives when it's ready. The live endpoint stays merged until a second language is ready, because one language gains nothing from the change and its answers would be slower. Adding a language would then cost about $5 in training and evaluation, plus a native speaker's time.

## What I would do differently

1. **Measure the signal before building the loop.** I measured the model's headroom before training anything, but not how many votes into Cebuano the app gets. When the scheduled loop was deployed, the whole table held 10 comparisons, and none were votes into Cebuano. A count-only scan at the start would have told me that traffic, not the pipeline, would be the bottleneck, and I'd have worked on traffic, or on the rater app, alongside the pipeline.
2. **Change the privacy page first.** Consent landed the same day the loop did, so every vote cast before then can never train. The page change was a few lines. On day one it would have cost nothing.
3. **Run long jobs off the laptop from the start.** A sleeping laptop cut short the cold-start retest and two adapter-test attempts. Running the requests from a small container fixed it, and should have been the default.
4. **Reconcile with the invoice after the first paid run.** The cost tracker undercounted until the billing report caught it, and published figures had to be corrected.
5. **Recruit a second rater early.** One speaker's blind scores are a veto, not proof of improvement, and their consistency with themselves isn't agreement between people. A second rater would also have given the slowest step a backup.

## What's next

- **First live results,** about 30 days after launch, around 2027-01-24. At current traffic they will probably be inconclusive, and they will be reported that way.
- **Fresh audit sentences.** Each audit reuses the frozen human-rated sentences. Replacing part of them each round is still to do.
- **A message when an audit is ready.** Today `flywheel remote status` says so, and nothing else does.
- **A cheaper scan.** The job reads the whole table each day. An index on voted comparisons, or an incremental scan, fixes that as the table grows.
- **DPO once votes arrive,** and the rater app at M7, which brings more raters and corrections.
