# 0025: Many languages, limited only by native speakers

**Status:** Accepted, 2026-12-27, with the defaults below for the open questions. Steps 1 to 4 are built and live, and step 5's picks and corrections are built. Seth set the goal: adding a language should be limited by finding native speakers, not by the software, process, architecture, workflow or tooling. This record turns that into a design and an order of work.

**Context.** Everything so far was built for one pair, English to Cebuano. A review of what a second language would take today found three kinds of coupling.

- **Code with Cebuano in it.** The prompt's language names, the FLORES codes, the teacher and the OPUS importer list only `en` and `ceb`, and CLI options default to `ceb`. This part is small: about 18 lines.
- **State that holds one language.** These matter more:
  - `Registry.live()` returns the one live version across every model. Promoting a second language's first model would retire the Cebuano model, which the app is serving.
  - The cycle has one state file, one `target_language` and one stage. Two languages can't be mid-run at once.
  - The endpoint serves one merged model. Adapters on a shared base were tested in `0022`, but nothing serves them.
  - In the app, the house model is fixed to English to Cebuano (`HOUSE_MODEL_SOURCE`, `HOUSE_MODEL_TARGET`), with one endpoint, a fixed label and a privacy page that names Cebuano.
- **A process that ran once, by hand.** Each step for Cebuano was a separate decision, run and write-up:
  - the baseline and the headroom check (`0011`)
  - the teacher and its quality check (`0017`)
  - the license review of 11 corpora (`0015`)
  - three spreadsheet rounds, each exported, emailed, scored and imported by hand
  - the gate's human check and the go-live steps (`0019`, `0021`)

  Most of it doesn't need repeating, but today nothing would repeat it automatically.

What carries over to any language unchanged:
- **The English source text.** The teacher translates Wikinews and Tatoeba sentences that were already cleared, and the FLORES articles are left out on the English side, so the leakage protection holds for every target.
- **The teacher's terms.** DeepSeek's terms allow distillation in any language.
- **The base model's license and GPU fit.**
- **The eval sets.** FLORES-200 covers about 200 languages with the same sentences.
- **The gate and its rules.**

Human-translated corpora aren't needed. Cebuano's model gained 8.5 chrF++ from teacher pairs, while human pairs alone gave a tie (`0016`, `0017`).

**Decision.**

1. **A language is a config file.** `configs/languages/<code>.toml` holds:
   - the app's code, the FLORES code and the name
   - a status: `onboarding`, `live` or `paused`
   - any corpora reviewed for it, each pinned by hash
   - its gate thresholds and monthly cap, which default to `configs/languages/default.toml`

   No language code appears in Python. Cebuano's file records what it already uses.

2. **Everything is keyed by language.**
   - The registry gets `live(language)`, and a promotion retires only the live version for the same language.
   - The cycle keeps its state per language. The daily job runs a pass for each language whose status is `live`, one after another, under the one-writer rule from `0024`.
   - One monthly budget is shared across languages, and each language has a cap inside it. The ledger records the language.

3. **Adding a language is one command and a state machine.** `flywheel language add <code>` writes the config, and the daily job moves the language forward, as the cycle does. It waits only for speakers and for failed rules:

   ```mermaid
   flowchart LR
     A[checks: FLORES, app support] --> B[baseline: base vs app models]
     B -->|no headroom| X[stop and report]
     B --> C[teacher translates the shared English text]
     C --> D{{speaker round 1: baseline, teacher check}}
     D -->|teacher fails| X
     D --> E[train, evaluate, automated gate]
     E -->|fails| X
     E --> F{{speaker round 2: human check before release}}
     F -->|fails| X
     F --> G[live: adapter on the shared endpoint]
   ```

   - **Headroom has a rule set in advance.** A base model that is already close to the app's models has nothing to learn, and the language stops with a report. The threshold is an open question below.
   - **Round 1 also calibrates the judge.** The judge's agreement with the speaker on pairwise choices is measured. A language whose judge agrees less than a level set in advance keeps the human check before release for every version, not only the first. Every language's first version gets the check before release, as Cebuano's did.
   - **Spending starts on a yes.** `language add` shows the estimate and needs `--yes`, inside the budget.
   - **Expected cost per language:**

     | Step | Cost |
     |---|---|
     | Baseline (fewer judge comparisons than M2's six-model study) | about $3 |
     | Teacher translations | about $0.50 |
     | First training and evaluation | about $5 |

     That is about $9 per language, plus the speakers' time.

4. **The rater app becomes the speakers' whole workflow.** It replaces the spreadsheets and moves from the stretch milestone to the front.
   - **Task types:**
     - scoring for the baseline, the gate check and audits
     - the teacher check
     - picking the better of two translations, and correcting a translation, for the training pool
   - **Raters and rounds:**
     - Each rater has a private invite link for one language.
     - Every queue hides known-good and deliberately wrong items, and repeats some items.
     - A round closes when it reaches its count, set in advance.
     - Agreement within and between raters is reported automatically.
   - **What Seth sees:** each language's rounds, their progress and rater quality, behind Modal's proxy auth.
   - **Unchanged from `0007`:** pseudonymous rater ids, hashed invite tokens, terms accepted before the first task, and public text only.
   - **It runs on Modal** as a web endpoint that scales to zero, on its own volume. The daily job writes task batches to it and imports finished work, so each volume keeps one writer.
   - **Raters' work trains the model.** Picks and corrections count toward a language's trigger, so a language can improve without app traffic. Corrections are the only signal that adds text no model wrote.

5. **One endpoint serves every language.** The endpoint runs the base model with one adapter per language (`0022`). A new language is a new adapter in the registry, with no change to deploy code and no new idle cost. A warm answer through an adapter takes about 7 seconds against 3.8 merged, which the late card in `0021` already absorbs. Cebuano moves to an adapter when the second language goes live.

6. **The app reads which languages are live.** Its house provider takes the language pair, the label ("AI Translate <Language>") and the adapter from a short list the flywheel publishes when a version goes live or rolls back. That replaces the fixed constants. Each language has its own daily cap inside the site-wide one. The privacy page is rewritten once to cover any language with a house model. Each language's `training_from` is the later of that change and the language going live. This work is in the app's repository and needs its own approval.

**What stays human, on purpose:**
- Finding speakers. That is the limit the goal asks for.
- Saying yes to a language's spending.
- Reviewing the license of a human-translated corpus. These are optional now.
- The speakers' rounds themselves.

**Order of work:**

| Step | What | Done when |
|---|---|---|
| 1 | Languages as config, and every piece of state keyed by language | Cebuano runs unchanged, and a test language can be promoted and rolled back without touching Cebuano's live model |
| 2 | Rater app for Cebuano: scoring rounds and audits | The next audit runs in the app, with no spreadsheet |
| 3 | `flywheel language add` and the onboarding state machine | A dry run of a new language reaches round 1 with no hand steps |
| 4 | Shared adapter endpoint, and the app reading live languages | Cebuano serves as an adapter, and a second adapter can go live with config alone |
| 5 | Picks and corrections in the app, counted by the trigger; DPO once there are pairs | Rater work starts a training run |

After step 4, a second language needs only a speaker. Step 5 can run alongside steps 3 and 4.

**Alternatives considered.**
- **Repeat the Cebuano process by hand for each language.** That costs weeks per language, and the process, not the speakers, becomes the limit.
- **Label Studio or Argilla for raters.** They would cover the scoring, but not the hidden checks, the repeated items, the queues per language or the import into the gate without glue code. That glue is most of the app. They stay the fallback if the app overruns.
- **One model trained on every language.** One adapter fits one GPU just as well, but a regression in one language would hold back every other, and the gate and rollback would stop working per language.
- **A merged model per language.** Cost grows with each language (`0022`).

**The open questions, answered with the defaults.** Seth approved the proposal and these defaults on 2026-12-27.
- **The headroom rule.** The base model must be at least 5 chrF++ below the best app model on FLORES devtest, or the language stops with a report. Cebuano's gap was 16 points. Step 3 builds it.
- **The judge agreement level.** On the pairs where a speaker's adequacy scores differ, the judge must pick the same side at least 75% of the time, over at least 30 such pairs. Below that, or with fewer pairs, every version of the language keeps the check before release. No language has been measured this way yet, so the level is set here, before any is, and changes only by an edit to this record. Step 3 builds it.
- **How the budget is shared.** First come, first served inside the shared $25 a month, with each language held to its own cap. The cap defaults to the whole budget, and it comes down in a language's file when a second language goes live.
- **Paying raters.** Volunteers for now. Paying is a budget question outside the software, and the app supports either.

**Step 1, as built.**
- `configs/languages/` has `default.toml`, `en.toml` for the source and `ceb.toml`. Cebuano's file holds what the cycle used before: its `training_from`, its audit after release, its run names and the three corpora from `0015`. A no-spend pass on a copy of the data built the same curated set and the same snapshot as before, teacher-1's.
- The registry gives each model a language, `live(language)` holds per language, and a promotion or rollback in one language leaves every other language's live model as it was. Tests show it with a second language.
- Each language has its own cycle state and its own pass. The ledger records the language, and each language's cap sits inside the shared budget. One scan of the app's table covers every live language.
- Data from before 0025 belongs to the first language. `flywheel migrate` moves it into that language's places once: imported events and teacher answers into a folder per language, the cycle's state, and a language on each ledger entry and model. Commands that write per-language data refuse to run before it. The job on Modal runs it before each pass.
- Two things wait for step 4. The endpoint serves one merged model, so only the first language's models can be deployed, and a failed audit in another language changes only the registry. The teacher stays shared by every language until one needs a different teacher.

**Step 2, as built.**
- **The app.** `flywheel/raters` is a FastAPI app on Modal, `flywheel-raters`, that scales to zero.
  - Its data is in SQLite on its own volume.
  - One container serves the raters' pages, the operator's page and the pipeline's calls, and commits the volume after each change, so there is one writer.
- **Raters.** `flywheel raters invite <code>` makes a pseudonymous rater and a private link, shown once.
  - The app keeps only the token's hash.
  - A rater accepts the terms before the first row, then scores one row at a time on a page that works on a phone, with the guide on every page.
  - The terms say how scores improve the models (which version people get, the teacher check, the judge's agreement) and that test-round scores stay out of training. They need a new version before corrections or picks train anything.
- **Blinding.** A round goes to the app as a blind sheet does: row ids, sentences and translations. The app also knows which rows are hidden checks, so the operator's page shows each rater's pass rate while the round is open. Which model wrote a row never leaves the pipeline.
- **The audit runs in the app.**
  - When a version goes live, the daily job writes the audit sheet and key as before, and publishes the round to the app.
  - On each later pass it collects the scores once a rater has finished every row, joins them to the key, and runs `audit decide`. That keeps the version or rolls it back with no hand step, then closes the round.
  - If the app isn't deployed or refuses the round, the sheet still goes out and `flywheel remote audit` works as before.
- **The operator's page** lists every round, each rater's progress and their hidden-check pass rate, behind Modal's proxy auth. `flywheel raters status` shows the same from the command line, and `flywheel raters forget <id>` deletes a rater's scores on request.
- **Tested.** Tests cover the store, the pages, the escaping, and the cycle publishing an audit and deciding it from the app's scores. A test deployment on Modal took a round from publish to collect through real links, and refused the operator's page without proxy auth.
- **Left for later steps:** repeated items to measure each rater's consistency, and picks and corrections (step 5). The teacher check became a round in step 3.

**Step 3, as built.**
- **One command.** `flywheel language add <code> --name <Name> --flores <code>` checks that FLORES-200 has the language, shows what onboarding may spend, and with `--yes` writes `configs/languages/<code>.toml` with the status `onboarding`. Merging that file and running `flywheel remote deploy` is the yes to the spending. The file has no `training_from`: its votes may train only from an hour after its first version goes live (step 4).
- **The daily job carries it forward.** Each pass runs the live languages, then moves each onboarding language as far as it can. Its state is in `cycle/<code>/onboarding.json` on the volume. `flywheel status` shows its stage and log.
  1. **checks:** stores FLORES dev and devtest for the language, finds the shared English text, and writes the baseline's eval config once, so its sentences are fixed before anything is translated.
  2. **baseline:** the base model and the app's three models on FLORES devtest, and the judge on the base against each, in both orders. It sets aside $3. At Opus 5.5's batch price, Cebuano's six-model baseline puts this one at about $2: $0.54 for translation and about $1.50 for the judge. Under 5 chrF++ of headroom, the language stops with the numbers.
  3. **teacher:** the teacher translates the 10,000 shared English sentences, up to $1. Cebuano's cost $0.50.
  4. **round 1:** two rounds go to the rater app, and are free.
     - The baseline round has 50 FLORES sentences for each of the four models, with 5 hidden checks of each kind.
     - The teacher check has 100 curated teacher pairs, half from each source. Its good checks are FLORES dev references, because a new language may have no reviewed human corpus. Its wrong checks are teacher answers under another sentence.
     - A speaker scores both rounds. The next pass collects them, leaving out a rater who missed the hidden checks.
  5. **passed, or stopped.** It stops if the low end of the 95% range for the teacher pairs' mean adequacy is under 4.0. Cebuano's was 4.60. The judge's agreement is recorded either way: on pairs where the speaker's adequacy differs between the base and an app model, the judge must pick the same side in both orders.
- **Two rules are new here.** The teacher's bar (4.0 at the low end) and the size of round 1 were not set before. They are set now, before any language is measured by them, in the `[onboarding]` section of `configs/cycle.toml`. The headroom and agreement rules are the defaults above.
- **Spending** follows the cycle's rules: nothing without `--yes`, and each step only if both the shared budget and the language's cap have room. The ledger records each step under `onboard-<code>`. On Modal, the baseline needs `OPENROUTER_API_KEY` and the teacher needs `DEEPSEEK_API_KEY` in the `flywheel-cycle` secret. Without them the language waits and says which key is missing.
- **Curation holds out per language.** Held-out text used to be checked across every language. All languages translate the same English, so a second language would have removed about a tenth of Cebuano's training pairs, and the other way round. A sentence held out in one language now says nothing about another's training pairs, since each language has its own model. On a copy of today's data, Cebuano's curated sets and report are byte for byte the same as before.
- **Where it stopped, on purpose.** A language that passed round 1 waited for step 4, since its first version couldn't be served until the endpoint took adapters. Step 4 carries it on.
- **Tested.** Tests run a test language from `language add` to a decided round 1, with every paid call faked and a real rater store: no hand step between the file and the decision, and no model id in what the app receives. Other tests cover the stages with fakes, the budget and cap, the headroom and teacher stops, the agreement rule at its edges, and curation with two languages. A no-spend pass for Ilocano on a copy of the data stored its FLORES sets, wrote its baseline config, counted 4,048 translation requests, and stopped before the baseline: "would spend up to $3.00; run with spending allowed".

**Step 4, as built, in the pipeline.**
- **One endpoint, named by language.** `flywheel serve deploy` serves every language's live version, from the registry, under the language's code: a request asks for `ceb`, not a version.
  - While one language is live, the endpoint serves that version's merged model, as before. It also still answers to the old name, `flywheel`, so the app keeps working until it reads the list.
  - From the second language on, every language is a LoRA adapter on the shared base, on the one GPU. The old name is refused then, since it would reach the untrained base. Two adapters stay on the GPU; more are swapped in from the container's memory, which vLLM supports but this project hasn't measured (`0022`'s open question).
  - Each adapter is fetched from Together into the weights volume the first time it is served.
  - The snapshot is taken after every language has answered a warm-up, so no first visitor pays for one.
- **The list the app reads.** A small CPU function on the same Modal app, `live_languages`, returns each live language's pair, its names for the prompt and the model to ask for, behind the same proxy auth. No version ids. It is deployed with the weights, so the list and what the GPU serves can't disagree, and reading it never wakes the GPU.
- **The daily job deploys it.** When a version goes live, or an audit rolls one back in any language, the job deploys the endpoint again for what the registry says. With nothing live in any language, it stops the endpoint. The step 1 rule that only the first language could be deployed is gone.
- **A new language's first version.** Once round 1 passes, the language's next stage is `first`. Its first pass of the cycle needs no votes: it trains on the curated teacher pairs, is evaluated against the base model on FLORES devtest with dev as the guard, and goes through the gate. Then:
  - A first version that passes is live on the shared endpoint, and the language's stage becomes `live`. From there the cycle carries it like any live language, with its own trigger, cap and audit.
  - A first version that fails the gate stops the language with the gate's report. The first version isn't retrained on the same data.
  - `language add` now shows this part of the cost before `--yes`: training up to the run template's limit, as Together prices it before it starts, and $3 to evaluate.
- **The check before release, set by round 1.**
  - Every language's first version gets a speaker's check before release, as Cebuano's did.
  - The check goes to the rater app as round 2, `gate-<run>`: the same 50 sentences, rule and blinding as an audit. The gate is applied again once a speaker has finished it.
  - After the first version, a language whose judge agreed with its speakers in round 1 goes live on the automated checks and is audited after, as Cebuano is. A language whose judge didn't agree keeps the check before release for every version. A language with no round 1, like Cebuano, keeps its own setting.
  - A version checked before release has no audit after it.
- **The app's side.**
  - The app reads the list from `HOUSE_MODEL_LANGUAGES_URL`, a plain repository variable, and asks for each pair's model by name. It has done so since 2027-01-01 (app PRs #47 and #51).
  - New answers are labeled "AI Translate" in every language, not "AI Translate <Language>". One label needs no app change per language. Stored comparisons keep "AI Translate Cebuano".
  - Once two languages are live, each gets 35 of the site-wide 50 a day.
  - The privacy page was rewritten once, with no list of languages, and deployed at 17:39:47 UTC on 2027-01-01. Cebuano's cutoff stays 25 December 2026. Any other language's is "before its own model first answered in comparisons".
- **Votes train from after a language goes live, with no hand step.** A language whose file sets no `training_from` may train on votes from an hour after its first version went live, from the registry's history, and never before the privacy page's deploy. The hour covers the app's 10-minute refresh of the list. The daily scan also reads votes for onboarding languages, since one whose first version is live gets them.
- **A bug found on the way.** The cycle's run names carry the base model's version, like `qwen3.5-9b-sft-cycle-1`, and eval config names didn't allow the dot. Cebuano's next cycle run would have failed when its evaluation started. Eval names now follow the same rule as run names.
- **Tested.** A test now takes a test language from `language add` to live with no hand step: round 1, its first version trained on fake Together, evaluated, gated, round 2 scored by a speaker in a real rater store, and served by the shared endpoint. Then the next pass waits for votes. Other tests cover the serving shapes, the published list, the rule for the check before release, a rollback in a second language redeploying both languages, and the run names. A guard in the tests now fails any test that would deploy to Modal or call Together.

**Step 5, as built: picks and corrections.** DPO runs are the second part of step 5 and aren't built yet.
- **A pick round.** Each row shows an English sentence and two translations, A and B, blind: the live version's and a rival's. The speaker picks A, B, both equally good or neither. They can also write the translation as they would say it, when the one they picked has a mistake or neither is right. The page has no script, so the box is always there and is optional.
- **The sentences are new.** The pick pool draws each shared source (Wikinews, Tatoeba) again with the teacher's seed and leaves out the teacher's sample. The live version never trained on these sentences, and none is close to FLORES. The pool is made once on the data volume, 2,000 sentences from each source, and no sentence is used twice.
- **The rival is Gemma 4 31B,** an app model whose answers may train (`0017`). Gemini can't be the rival, because its answers may never train, and the config refuses it. DeepSeek can't either, because the account's OpenRouter privacy setting refuses it.
- **Hidden checks.** Each round has 4 rows where one side is a FLORES dev reference and the other is another sentence's reference. Picking the reference passes. The operator's page shows each rater's pass rate, as for scored rounds. Check rows never become events.
- **What trains.** Once a speaker finishes a round, the next pass turns each pick into an event with source `raters-picks`:
  - A pick of A or B is a preference for it. DPO pairs it against the other side.
  - "Both" is a preference for both. It gives SFT text but no DPO pair.
  - A translation the speaker wrote is a new signal, `correction`. It is chosen over both answers, so it gives SFT text and two DPO pairs. If the speaker typed one of the answers again, that counts as a pick of it.
  - "Neither" with nothing written is counted and dropped.
  - Corrections are scrubbed like any other event. The terms clear picks for training, and the app accepts no pick before the terms, so no `training_from` applies to them.
- **The trigger counts them.** A language's run starts on its app votes plus its speakers' picks and corrections, toward the same `min_new_votes`. A language can improve with no app traffic.
- **One round open at a time.** While a language is live and has an active speaker, the daily job keeps one round open, 40 sentences plus 4 checks. It makes the next round only once the last is finished, so spending follows the speakers' work. `0026` changed this: rounds are now made before the speaker runs out, inside a daily budget, and a round costs at most $0.43.
  - A round costs the live version's Modal call, at most $0.54 and usually far less, plus the rival's few cents on OpenRouter.
  - Each round needs room in both the shared budget and the language's cap, and is recorded in the ledger as `picks`.
  - A round needs `OPENROUTER_API_KEY` in the `flywheel-cycle` secret, and waits for it with that message before anything is spent.
- **New terms, version 2.** Picks, and the translations a speaker writes, train new versions of the model, and a speaker's own words may come back when the model translates. Scores still stay out of training. Every rater accepts the new terms on their next visit, before any more work.
- **Tested.** Tests cover:
  - the store: pick rounds, checks, the migration of the live database, and forgetting a rater
  - the pick page and its escaping
  - building a round: blind sides, ties left out, the same result every time
  - every kind of pick becoming SFT text and DPO pairs
  - the cycle opening a round, collecting it, opening the next with new sentences, and waiting for money or the key

**Consequences.**
- Steps 1 to 4 are mostly plumbing with tests, and change nothing users see for Cebuano until the endpoint moves to adapters.
- The rater app becomes the most important piece of tooling, because every language depends on it.
- The cost of adding a language falls to about $9 and the time it takes speakers to finish two rounds.
