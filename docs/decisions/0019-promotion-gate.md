# 0019: How the promotion gate decides

**Status:** Accepted, 2026-12-09

**Context.** Plan section 8 sets the gate. A candidate becomes the challenger when it beats the version it would replace in four ways: chrF++ beyond the confidence interval, a judge win rate of at least the run config's threshold, no regression on a guard set, and a blind human check. The run config fixes the thresholds before training (`0013`). M4 builds the command that applies them (`0018`).

**Decision.**

- **`flywheel promote <model>` decides from stored results only.** It makes no API calls, so it can be rerun at no cost and anyone with the same files gets the same answer. It takes the candidate's eval run (`--eval`), the same pair on the guard set (`--guard`) and, optionally, the baseline run of the app's compare models (`--position`).
- **The version to beat comes from the registry, not from the eval config.** It is the live version, or the candidate's own base model before any version is live. The command refuses an eval that compares with anything else, so a candidate cannot be gated against a weaker opponent.
- **The run config must be unchanged since registration.** Its hash is checked, as for the model card, so the thresholds applied are the ones set before training.
- **The four checks:**
  - chrF++ on the eval set must be higher, with the low end of the 95% interval above zero.
  - The judge win rate must be at least the run config's threshold.
  - chrF++ on the guard set must not be lower, with the high end of the 95% interval at or above zero. A drop within the interval is a tie and passes.
  - The human check uses only rounds that scored both models blind on the same sheet. Scores are paired by sentence. Adequacy and fluency must each not be lower beyond the 95% interval, so with about 100 sentences this is a veto, not proof of improvement. A round whose hidden checks failed is left out. The check waits until at least 90% of the planned sentences are scored for both models, so a half-finished sheet cannot pass it.
- **Three outcomes.** A failed check fails the gate: the model is held as a candidate and the failure is written to the history with its evidence. When every check passes, the model becomes the challenger in the registry, and the version it replaces is retired. A check with no results yet, such as a guard set not run or a round not back, leaves the gate waiting and records nothing.
- **One attempt per model.** A model that failed the gate cannot be gated again. A new attempt is a new run with a new name, so a model cannot be retried until it passes.
- **The challenger report** goes to `data/gates/<model>.md` and `.json`. It shows each check's rule, result and measurement, and, when `--position` is given, chrF++ against each of the app's compare models with paired gaps. Positioning never decides the gate.

**First use.** `qwen3.5-9b-sft-teacher-1` against Qwen3.5 9B. It passed on 2026-12-21 and is the challenger:

| Check | Result | Measured |
|---|---|---|
| chrF++ | pass | +8.49 [+7.99, +9.03] on 1,012 devtest sentences |
| Judge | pass | 86% [81%, 90%], threshold 55% |
| Guard set | pass | +8.59 [+8.05, +9.10] on 997 dev sentences, 54.49 against 45.91 |
| Human | pass | round m2-b, 99 sentences: adequacy +0.87 [+0.64, +1.09], fluency +0.73 [+0.53, +0.93] |

Positioning, on the same devtest sentences:

| Model | chrF++ | Gap |
|---|---|---|
| Gemini 3.8 Flash | 61.70 | −7.41 [−8.01, −6.84] |
| DeepSeek V4.1 Flash | 60.24 | −5.95 [−6.51, −5.42] |
| Gemma 4 31B | 59.72 | −5.44 [−5.98, −4.91] |
| `qwen3.5-9b-sft-teacher-1` | 54.28 | |

**The human round.** The speaker scored both models blind, on the same sheet as round m2-b, and passed every hidden check. The trained model averaged 3.41 for adequacy and 3.50 for fluency, against 2.55 and 2.78 for its base. 41% of its answers scored 4 or 5 for adequacy, against 12% of the base's. That clears the veto with room to spare. It is still well below Gemini 3.8 Flash, which scored 4.64 on the same sheet. Two things were fixed in the returned sheet before import:

- The spreadsheet had dropped the leading zeros from two all-digit row ids. The importer now restores them when exactly one id in the key matches.
- One fluency score was "22", off the scale, on the base model's answer. That row was left unscored rather than guessed, which removed one sentence from the comparison. Scoring it as 2 would only have widened the gap, since the trained model scored 3 and 3 on that sentence.

**Limits.** The guard set the run configs name is FLORES dev, which comes from the same kind of articles as the devtest eval set. It catches a gain that holds only on devtest, but it says nothing about other kinds of text, such as short everyday sentences. It was set before training, so it stays for this run. A guard set from a different kind of text is a candidate for the next run config.

**Alternatives considered.** Requiring the low end of the judge win rate's interval to clear the threshold would be stricter, but the run configs state the threshold as a rate, so the point estimate is applied as written. Recording a waiting gate as a hold would fill the history with decisions that were never made.

**Consequences.** The guard set run cost $0.15 on Modal, as billed, with no failed answers. The gain there matches the one on devtest, so the result does not depend on which FLORES sentences were held back. The human round for teacher-1 is 200 rows on the same sheet as round m2-b, which has 510 rows in all. The pass unblocks M5, whose go-live steps are in `0021`.
