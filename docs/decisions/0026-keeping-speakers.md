# 0026: Keeping speakers: work that never runs out, progress they can see, and admins for each language

**Status:** Accepted, 2027-01-01, with admins for each language and the defaults below for the open questions. Steps 1 and 2 are built. Seth set the goal: once a native speaker agrees to help train the models, keep them. Don't block their work, let them carry on without help, and track their progress.

**Context.** `0025` made the rater app the speakers' whole workflow. It works for one speaker that Seth talks to directly, but three gaps would lose speakers once there are several languages.

- **Work runs out.** The daily job opens one pick round of 40 rows at a time, and only after the last one is finished (`0025` step 5). A speaker who finishes a round in an evening waits up to 24 hours for the next. The page says "All done" and gives no idea when more will come.
- **A lost link can't be recovered.** Each speaker has one permanent link, and the app keeps only its hash, so nobody can show it again. A speaker who loses it has to be invited again. They get a new rater id, and their history and hidden-check record are split in two.
- **Nobody sees progress in one place.**
  - Speakers see nothing of their own: not how much they've done, and not whether it went into a model.
  - Seth sees each round's progress in `flywheel raters status`, or on an operator's page behind Modal's proxy auth. That page needs Modal keys in the request headers, so it doesn't really work in a browser.
  - Neither shows how close each language is to its next training run, what it has spent, or which speakers' work is in the live model.
- **Admin is one person with a command line.**
  - Only Seth can invite a speaker, with `flywheel raters invite`.
  - There is no way to cancel a round or pause a speaker.
  - `raters forget` deletes a speaker's answers in the app, but not their record, and not the copies already imported into the training data on the `flywheel-data` volume.

  The goal in `0025` is that finding speakers is the only limit. As long as every speaker goes through Seth, Seth is the limit.

**Decision.**

1. **Work stays ready ahead of the speaker.**
   - **The next round is made before it's needed.** When a speaker's open pick rounds have fewer than 10 rows left, the rater app asks the cycle to prepare the next round now instead of at the next daily run.
     - It calls a new function on `flywheel-cycle`, `prepare_picks(language)`. That function runs only the pick step from `0025` for that language.
     - It takes the same lock as the daily pass, so `flywheel-data` keeps one writer (`0024`). If the lock is held, it does nothing, and the daily pass makes the round.
   - **Spending stays capped.** Each language gets a daily pick budget, `picks.daily_usd`, inside its monthly cap and the shared budget. When it's used up, the page says "Today's set is done. More tomorrow." instead of "All done".
   - **A round's worst case comes down.** The live model's translation call for a pick round gets its own timeout, sized for 40 sentences: 600 seconds instead of 1,800. The worst case per round falls from about $0.79 to about $0.43, so the same cap covers more rounds. What a round really costs is recorded in the ledger as before.
   - **The wait is honest.** While a round is being made, the page says so and gives an estimate, usually a few minutes. The cold start is about 30 seconds.

2. **Speakers see their own progress.**
   - **Each page** shows rows done in the current round, rows done today, and rows done in total.
   - **A "Your work" page** lists each model version that trained on their picks and translations: how many of their rows went in, and when that version went live. The cycle knows this because each event carries the speaker's `rater_id` and each snapshot's manifest lists its events.
   - **Check results stay hidden,** so the checks stay blind.

3. **Optional email sign-in, with no passwords.**
   - **The invite link stays the way in.** A speaker may also add an email address from the "Your work" page. After that, they can ask for a sign-in link from a public page at any time.
   - **A sign-in link** works once, expires after 15 minutes, and is stored only as a hash. It starts a session in a cookie that lasts 30 days. The cookie is HttpOnly, Secure and SameSite=Lax, and every form carries a CSRF token.
   - **The sign-in page gives the same answer** whether or not it knows the email, so nobody can use it to find out who is a speaker. Requests are rate limited per email and per IP address.
   - **Where the email lives.** Only in the rater app's database. It never appears in exports, `collect`, events, the repo or the volume the cycle writes. `forget` and a full delete remove it.
   - **The terms text is updated** to say that email is optional and what it's used for. A speaker agrees when they add an address, so nobody is asked to accept the terms again for this.
   - **A lost link is replaced, not re-invited.** An admin can issue a new link for the same speaker id. The old link stops working, and their history and check record stay whole.

4. **Admins for each language.**
   - **Two roles.**
     - The **owner** is Seth. The owner manages admins, sees every language, and does everything an admin can. The first owner is set by email in a Modal secret.
     - A **language admin** is limited to the languages they're given: a Cebuano coordinator, for example, can recruit and manage Cebuano speakers without Seth. One person can admin several languages, and an admin can also be a speaker, under a separate speaker id.
   - **Admins sign in** with the same email links as speakers. The console replaces the proxy-auth page.
   - **What an admin can do, for their languages only:**
     - Invite a speaker and copy their link, or issue a new link for a lost one.
     - Pause and resume a speaker, which turns their link off and on with nothing deleted.
     - Delete a speaker completely (below).
     - Cancel an open round, keeping or discarding the answers already given.
     - Pause and resume pick rounds for the language.
   - **What stays with the owner:**
     - Adding and removing admins.
     - Budgets, caps and language status. These stay in `configs/` and change only by a merged pull request, so only Seth says yes to spending (`0025`).
   - **What admins never see:** which rows are hidden checks, which model wrote a row, and speakers' emails. Admins see pass rates, not the checks themselves.
   - **Every admin action goes in an audit log:** who did it, what they did, to which speaker or round, and when. The owner sees the whole log, and a language admin sees their languages' entries.
   - **Every action is also a command,** such as `flywheel raters pause`, `cancel`, `delete`, `new-link` and `admins`, so scripts and tests use the same paths.

5. **One view of progress toward every model.**
   - **For each language:**
     - its speakers, each one's last visit, and rows done today and in total;
     - votes and picks counted toward the next run, for example "137 of 200";
     - spend this month against the language's cap and the shared budget;
     - the live version, which speakers' work is in it, and the stage of any run in progress.
   - **A summary page** covers all of a person's languages on one screen. For the owner, that's every language.
   - **The numbers come from the cycle.** After each pass, and after each `prepare_picks`, the cycle sends a short status to the rater app with a new `report` call. The console shows it with its time. The rater app never reads `flywheel-data`, and the cycle never writes the rater app's volume directly, so each volume keeps one writer.
   - **`flywheel raters status`** shows the same as the console, and the daily log notes any speaker with work waiting who hasn't visited in 7 days.

6. **A full delete reaches the training data.**
   - **In the app, at once:** the speaker's answers, their email, sessions and record. Their id is kept only as deleted, so it's never given to anyone else.
   - **On the next pass of the cycle:** every event with their `rater_id` is removed from the volume, along with their row-level scores and picks under `ratings/`. Snapshots built from then on leave them out.
   - **What a delete can't undo.** A model already trained on their work keeps what it learned. Published totals and averages, such as a gate result, stay as published, since they never named anyone. The delete screen and the terms both say this plainly.

7. **Cancelling a round is something the cycle understands.**
   - **A cancelled pick round** is converted with the answers kept, or dropped, as the admin chose. The cycle then makes the next round as usual.
   - **A cancelled scoring round** that a gate check or an audit is waiting on never decides anything from partial answers. On its next pass, the cycle publishes a fresh round with new sentences.

8. **Optional email notes**, only for speakers who gave an address:
   - one when work is waiting and they haven't visited in 3 days, at most once a week;
   - one when a model version they helped train goes live.

   Each note has a one-click way to stop them. Notes are sent by the rater app, which holds the emails, and the cycle's status tells it when.

**Order of work:**

| Step | What | Done when |
|---|---|---|
| 1 | Work ready ahead: `prepare_picks`, the shared lock, the daily pick budget, the shorter timeout, honest waiting pages | A speaker who finishes a round finds the next within minutes, inside the cap, with no daily run in between |
| 2 | Progress: the cycle's `report`, the speaker's page and "Your work", a richer `raters status` | A speaker can see which live version includes their work |
| 3 | Sign-in: email links, sessions, optional email, a new link for a lost one | A speaker who lost their link signs in by email and keeps their history |
| 4 | Admin console: roles, the actions, the audit log, the commands, the full delete through to the volume, cancelled rounds in the cycle | A language admin invites, pauses and deletes a speaker of their language, and can't see or touch another language |
| 5 | Email notes | A speaker gets one note when their model goes live, and can stop them in one click |

Step 1 needs no email, and it does the most to keep speakers, so it goes first. Steps 3 to 5 need an email provider.

**Costs.**
- The rater app still scales to zero, and the console adds no idle cost.
- Email through Amazon SES costs $0.10 per 1,000 messages, so close to nothing at this scale.
- Pick rounds cost what they cost today, with more of them inside the same caps.

**Alternatives considered.**
- **Keep the links, and have Seth reissue them by hand.** This is fine for one speaker. It doesn't work with many languages, and it keeps Seth as the limit.
- **The app's Cognito user pool.** It would tie speakers to the translation app's accounts and passwords, and it needs changes in the app's repository. Speakers only need to get back to their work.
- **Passkeys.** They're strong, but speakers use a mix of shared and older phones, and a lost device means losing access. An email link is enough for the work being protected, and passkeys can be added later.
- **A hosted auth service** such as Auth0 or Clerk. It means another vendor and another bill, and it would hold speakers' emails outside this project.
- **Label Studio or Argilla,** which have users and roles. `0025` already ruled them out because of the glue code, and their roles don't know about the cycle, budgets or training.
- **Only an owner, no language admins.** It's simpler, but recruiting stays with Seth. Adding roles later would mean changing every permission check, so they're built in from the start.

**The open questions, answered with the defaults.**
- **The email provider.** Amazon SES, in the AWS account the app already uses, sending from an address at moretosay.org. Seth creates a send-only IAM user and verifies the domain, since those steps are his to run. If SES isn't wanted, Resend is the fallback, and only the sender changes.
- **The daily pick budget.** $2 per language. That's at least 4 rounds, or 160 rows a day, at the worst case, and usually far more at real cost.
- **How long a session lasts.** 30 days. A sign-in link lasts 15 minutes.
- **How often reminders go out.** At most once a week, only when work is waiting and the speaker hasn't visited in 3 days.
- **What a language admin can change.** Speakers and rounds in their languages. Not budgets, caps, language status or other admins.

**Step 1, as built.**
- **The app asks.** When a speaker who accepted the terms opens their page with fewer than 10 pick rows left in their language's open rounds, the rater app starts the cycle's `work` function with the task `picks` for that language, after the page is sent.
  - It asks at most every 30 minutes per language.
  - It doesn't ask again on a UTC day when the cycle said the day's budget is used up or rounds are stopped. The daily pass takes those up.
  - The test deployment never asks.
- **The lock is the cycle's one writer.** `work` already runs one call at a time (`0024`), so a pick task waits for the daily pass or an audit instead of skipping. It runs `flywheel picks <code> --yes`: the same pick step the daily pass runs, for one language.
- **Rounds ahead.** The pick step collects every finished round, then makes a new one when the speaker with the fewest rows left has fewer than 10, with at most two rounds open.
  - A speaker must have accepted the current terms. Before, an invited speaker was enough, so a round could be made and paid for before anyone could answer it.
  - Pick state from before, with one round open, carries on.
- **The daily pick budget.** `[picks] daily_usd = 2.0` in `configs/cycle.toml`, counted from the ledger's `picks` entries for the language since midnight UTC. The month's budget and the language's cap are checked first, so a language out of money for the month says so instead of "tomorrow".
- **A shorter limit for small batches.** A Modal call of 100 prompts or fewer runs on `generate_small`, which stops at 600 seconds. A pick round's worst case is now $0.18 for the live version plus $0.25 for the rival: $0.43, down from $0.79. Evaluations of FLORES-sized sets keep the 1,800-second limit.
- **The cycle answers.** After each pick step that may spend, the cycle tells the rater app what it found: `ready` (made, or not needed), `today` (the day's budget is used up) or `stopped` (no key, the month's budget, the pool used up, nothing live, or no speaker who accepted the terms). A pass without spending leaves the app as it was.
- **What a speaker with nothing to do sees:**
  - "The next set is being prepared", for up to 30 minutes after an ask the cycle hasn't answered. The page reloads every minute.
  - "Today's set is done, thank you", when the day's budget is used up.
  - "All done" otherwise, and always in a language that has never had a pick round, so nobody is promised a set that may not come.
- **Tested.** Tests cover a round made at 9 rows left and not at 10, two open rounds, the state from before, the daily budget, the month checked first, terms required before spending, the app asking once and not again that day, each waiting page, the shorter limit, and `flywheel picks` end to end. Every paid call and the rater app are faked.

**Step 2, as built.**
- **The cycle reports.** After each language's pass that may spend, and after each `flywheel picks`, the cycle sends the rater app a short report with the new `report` call. The app keeps the newest one for each language. A report that fails is noted in the cycle's log and never stops the pass.
- **What's in a report:**
  - the cycle's stage, the last count toward the trigger and how many start a run;
  - this month's spend on the language, its cap, and what's left in the shared budget;
  - every version that went live, numbered in the order they did, with when each was live and how many of each speaker's picks and translations it learned from;
  - each speaker's rows that cleared curation into the newest snapshot but aren't in the live version yet.
- **How rows are counted.** Pick events now carry the speaker's id in `context.rater_id`, as PLAN.md always said they would. A version's rows are the distinct events behind its snapshot's examples, so several DPO pairs from one pick count once. The trigger's count and the snapshot it came from are now kept in the cycle's state.
- **What a speaker sees.**
  - Each row's page says "12 of 44 in this set · 30 today · 312 in all", with a link to "Your work".
  - "Your work" lists each version that learned from their picks and translations, with its dates, how many of theirs are ready for the next version, and how close the next version is ("when 200 new picks and votes are in. So far: 137").
  - It says that scores never train, so only picks and translations count.
  - It shows no model ids, no other speaker's numbers and no hidden-check results.
- **What the operator sees.** `flywheel raters status` adds each speaker's answers today and in total and when they last answered. For each language it shows the stage, the count toward the next run, the month's spend, the live version, each version's rows by speaker, and what's waiting. The proxy-auth page adds a table of languages.
- **Speakers who are away.** After each report, the daily log notes any speaker who has rows waiting and hasn't answered in 7 days, or ever.
- **Tested.** Tests cover the activity counts, the stored report, the progress line, "Your work" with and without a report (no model ids, no one else's numbers), the operator's table, the report's rows across two versions with a repeated DPO event, what's waiting, the note about a speaker who is away, a report that fails, and `raters status`.

