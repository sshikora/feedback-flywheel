# 0021: How the app shows a model that wakes slowly

**Status:** Accepted, 2026-12-11. Live since 2026-12-25 in free English-to-Cebuano comparisons, after `qwen3.5-9b-sft-teacher-1` passed the gate (`0019`). The translation app's side is in its own repository.

**Context.** `0020` showed that a request that finds the model asleep takes 30 to 40 seconds, against the app's 12-second limit per model. Seth chose three things: remove the slow first answer (done in `0020`), show the trained model's card when its answer arrives, and keep the model awake for a few minutes after each request.

**Decision.**

- **Its own model type in the app.** AI Translate Cebuano is a `CompareModel`, outside the app's `AIModel`. The translator, translate calls and the daily model health check all take an `AIModel`, so none of them can reach it. It never appears in the translator's model list.
- **When it joins:** free comparisons from English to Cebuano only, while a site-wide cap of 50 requests a day lasts. Wake-ups count against the cap. The app turns it on only when `HOUSE_MODEL_ENABLED` is true and the endpoint settings are present.
- **The card arrives late.**
  - Its request starts with the other models and has 60 seconds.
  - If it answers within the others' time, its card comes back with them.
  - Otherwise the comparison comes back with its card pending, and the API writes the answer into the stored comparison when it arrives.
  - The web app shows "AI Translate Cebuano is waking up" and asks `comparisonCandidate`, which waits up to 45 seconds a time. That stays under the load balancer's 60-second limit, and it works whichever API task ran the model.
- **Votes stay honest.** The answer is never written after a vote, because that vote was cast without it on screen. The flywheel's import already treats an answer that never arrived as missing, not as a loss, so no change was needed there.
- **Details and reverse checks** call a model's normal translation, which the house model doesn't offer. For an answer only the house model gave, the details button is hidden and the reverse check uses Gemini.
- **Its prompt names the languages,** as in training and evaluation ("from English to Cebuano"). The app's plain prompt for the other models uses codes ("from en to ceb"), which the flywheel's prompt module had wrongly said it matched.
- **Wake-up:** picking English to Cebuano as a free user wakes the GPU. Each API task sends at most one wake-up per two minutes.
- **The live endpoint:**
  - It stays awake 3 minutes after each request, so a visitor's later comparisons are fast.
  - Every route sits behind Modal's proxy auth, including vLLM's sleep and wake routes, which its own key does not cover.
  - The cold-start test deploys a separate app, so a test can never replace the live endpoint.
  - `flywheel serve deploy` refuses a model the gate has not passed.

**Cost.** A request that finds the model asleep keeps the GPU up for about 3.5 minutes, about 7 cents at $1.19 an hour. With the cap of 50 a day, the most it can cost is about $3.50 a day. At about 5 visits a day it is about $10 a month. A request that finds it awake adds only the time its own answer takes.

**Going live, in order.**

1. The gate passes, so the model becomes the challenger (`0019`).
2. Create a Modal proxy auth token in Modal's settings, and allow it in the `main` environment with `modal workspace proxy-tokens allow <token id> main`. A token scoped to environments is refused everywhere else with "invalid credentials".
3. Run `flywheel serve deploy qwen3.5-9b-sft-teacher-1 --yes`, and note the URL.
4. Add `HOUSE_MODEL_URL`, `HOUSE_MODEL_KEY`, `HOUSE_MODEL_PROXY_KEY` and `HOUSE_MODEL_PROXY_SECRET` to the app's secret. Then add them to its task definition and deploy workflow. Until those keys exist, the task must not reference them, or it fails to start.
5. Name Modal on the app's about page as the host for this model, and say it neither stores text nor trains on it.
6. Set `HOUSE_MODEL_ENABLED=true` and send one comparison from English to Cebuano as a check.

**Going live, as it happened.** Three faults surfaced, and none affected the other models.

- The values copied into the app's secret came from a template that kept placeholder values and comments on the same lines. The secrets script copies values exactly as written, so the API got a URL of `...` and refused it. Values in `.env` now sit on their own lines, with no comments.
- The proxy token was scoped to environments and had not been allowed in `main`, so Modal answered 401.
- The first start built the snapshot. It kept a container up for about 25 minutes, and Modal billed about $0.25 for that hour and the checks.

After the fixes, a comparison that found the model asleep returned the three other answers in 4.6 seconds, and the house model's answer followed at 26 seconds. A comparison while it was awake returned all four together in 2.4 seconds. The awake answer left "harbor" in English and used the wrong word for lunch. That fits the speaker's adequacy score of 3.41: it is live, and still clearly behind the app's other models.

**Consequences.** The live model's first answer in a visit arrives after the others. Votes cast before it arrives don't count for or against it, so it may collect fewer votes than the other models. Its share of shown answers is worth reporting with the first results after 30 days.
