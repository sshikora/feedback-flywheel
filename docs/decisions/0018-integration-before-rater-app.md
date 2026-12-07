# 0018: Put live integration and the automated loop before the rater app

**Status:** Accepted, 2026-12-07. Changes the milestone order in the plan, and `0007`'s timing for the rater app.

**Context.** The plan's goal is unchanged: public proof for an AI platform or applied AI engineering role. Of the four things it should show, production integration is the strongest proof, and the plan reached it last. M4 built a rater web app first, M5 put a model live, and an automated loop waited for the stretch milestone.

The first model worth putting in front of users now exists. `qwen3.5-9b-sft-teacher-1` beats its base by 8.5 chrF++ with an 86% judge win rate (`0017`). The spreadsheet already does what the rater app was for. The blind sheet with hidden checks has run twice with one native speaker, and every check passed both times.

**Decision.**

- **M4 is the promotion gate and the serving host.** It covers `flywheel promote`, the guard set check, the human check by spreadsheet, the cold-start test and the choice of host. The rater app is no longer part of M4.
- **M5 is unchanged:** the model goes live in the app.
- **M6 starts with the automated loop.** `flywheel cycle` runs the whole path on a schedule: load new votes, curate, build, train, evaluate and apply the gate. It starts a run only when enough new examples have cleared curation, within a monthly budget set in config, so no run needs approval on its own. How it receives the app's votes is decided then. The launch polish follows.
- **The rater app moves to M7, the stretch milestone.** Corrections, the one signal that can teach the model text no compare-set model wrote, wait with it.
- **DPO waits for real votes.** A vote is a preference pair, so DPO is where user choices train the model most directly. Synthetic pairs from a second teacher, Gemma 4 31B in `0017`, would test the same machinery without users, and are deferred.
- **The README leads with the result now,** without waiting for M4.

**Not decided here.** The gate requires a human round for every version. An automated loop cannot wait weeks for a spreadsheet each time. Whether later versions keep the human round, or have a sample audited after release, is decided at M6. `qwen3.5-9b-sft-teacher-1` was registered with `human_check = true`, so its own gate keeps the human round.

**Alternatives considered.** Building the rater app first adds raters and corrections sooner, but costs one to two part-time weeks before anything is live. Dropping the human check now would speed up M4, but the gate was pre-registered, and changing it after seeing a result would weaken it.

**Consequences.** One native speaker remains the only human signal until M7, so the human check stays a veto on about 100 sentences, not proof of improvement. M5 can start once the first gate passes, without waiting for an app.
