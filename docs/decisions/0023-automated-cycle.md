# 0023: The automated cycle, and an audit after release

**Status:** Accepted, 2026-12-25. The command is built, and the app's privacy page has named Together AI since 07:02 UTC that day, so votes cast from 07:03 on may train. Running it on a schedule on Modal comes next.

**Context.** `0018` left two questions for M6. How does the loop receive the app's votes, and does each new version wait for a native-speaker round before release, or get audited after? The first version's human round took about ten days to come back. A loop that waits that long on every version is automated only up to the gate. `0009` also requires that votes train only after the privacy page names the training provider, and only votes cast after that change.

**Decision.** Seth chose all three of these on 2026-12-25.

- **Later versions are audited after release.** A run config's `human_check` can now be `"after"`:
  - The gate applies the automated checks (chrF++, the judge and the guard set), and a pass puts the version live.
  - The cycle then writes a blind sheet of 50 sentences, with the new version and the one it replaced side by side.
  - `flywheel audit decide` applies the same rule as the human check before release: neither adequacy nor fluency may fall beyond the 95% interval.
  - A failed audit rolls back. The new version is retired, and the one it replaced comes back and is redeployed, all in one registry transaction with the evidence. This is the only way a status moves back (`0013`).
  - If no earlier version exists, the endpoint is stopped and the app's switch should be turned off.
  - The first version keeps the human check it was registered with, which it passed (`0019`).
- **Votes train once the privacy page names Together.** The app's about page will say that votes on comparisons into Cebuano train AI Translate Cebuano at Together AI. It names what is removed first and says the training file is deleted after each run. The cycle config's `training_from` is the moment that page went live, 2026-12-25 at 07:03 UTC, the minute after the app's deploy finished. Votes before it never train.
  - The flywheel now deletes each training file from Together once its job has finished. Together says it does not train on customer data without opt-in, but it states no retention period for uploaded files, so the deletion is ours to do.
  - The scrubber removes emails, phone, card and ID numbers, IP addresses and keys, but not names, and the page says so.
- **The cycle follows data, not the calendar** (`0008`). `flywheel cycle` moves the loop forward each time it runs, and stops when it must wait:
  1. Load the newest votes, curate, and build a Cebuano snapshot.
  2. Start a run only when the snapshot holds at least `min_new_votes` (200) more votes cleared for training than the live version learned from, and only within the monthly budget ($25).
  3. Write the run's config from the template before training, along with the eval and guard configs against the live version. The registry keeps the run config's hash, so the gate is still set in advance. Each file is written once, and a rewrite with other settings is refused.
  4. Train. Together's estimate plus the amount set aside for evaluation must fit what is left of the month.
  5. Evaluate on Modal, judge, and report.
  6. Apply the gate.
  7. Go live, and write the audit sheet.
  8. Wait for the audit.
- **Spending needs `--yes`.** Without it, the cycle reports what it would do and sends nothing, not even the training file. The scheduled job runs with it, inside the budget. A ledger records what each run spent.
- **It will run on Modal, on a schedule.** The data and registry go to a private Modal volume, and the keys to Modal secrets. Nothing depends on a laptop, and user data never reaches GitHub. That is the next change.

**First run.** On the current data, `flywheel cycle` rebuilt the same Cebuano snapshot the live model trained on. It found 0 votes cleared for training and did nothing, as expected before the privacy page changes.

**Alternatives considered.** A human round before every release is safer, but each version waits one to two weeks, so the loop is automated only up to the gate. Choosing per run is possible through the run config, but the template sets `"after"` so the default loop doesn't stall. Retraining on a calendar would pay for runs with nothing new to learn from.

**Limits.**

- The audit reuses the frozen human-rated sentences, as every round has so far. Replacing part of them each round (plan section 11) is still to do.
- An audit can leave a worse version live for as long as the speaker takes to score it. The daily cap bounds how many people see it.
- The cycle's run configs live in the data directory, not in the repository. The registry's hash proves they were not edited, and the public run history page should show them.
