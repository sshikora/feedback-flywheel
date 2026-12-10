# 0020: Cold-start test, and what Modal really bills

**Status:** Accepted, 2026-12-10. Modal, with GPU memory snapshots, is the serving host. The test does not meet the 12-second rule in `0005` as written. Seth chose options 1, 2 and 3 below. The retest removed the slow first answer (option 3). The app lets the challenger's card arrive late (option 1), and the model stays awake for a few minutes after each request (option 2).

**Context.** `0005` made live serving depend on a test at M4: a pre-warmed model must reliably answer within 12 seconds, because the app gives each model 12 seconds and returns every answer together. `qwen3.5-9b-sft-teacher-1` is the first model that may go live.

**How it was tested.** `flywheel serve test` deploys the model on Modal as an OpenAI-compatible endpoint that scales to zero, on the same L4 GPU and vLLM version as offline evaluation. Before each start it waits until no container is running, so every start is cold. It then times three things as the app would see them:

- **Ready:** from the wake-up request until the health check answers.
- **First answer:** one FLORES sentence, sent with the app's prompt and Qwen's sampling settings.
- **Warm answers:** ten more sentences while the container is up.

Two ways of starting were tested:

- **Plain:** load the 17 GB of weights from the volume on every start.
- **Snapshot:** load once, put vLLM to sleep, and let Modal save the container's CPU and GPU memory. Later starts restore it. The first three starts made the snapshot and are left out of the results.

**Results.**

| | Ready | First answer | Cold to first answer | Warm answer |
|---|---|---|---|---|
| Plain, 1 start | 221 s | 18.7 s | 239 s | 3.6 s median |
| Snapshot, 10 starts | 17.0 s median, 33.9 s worst | 16.2 s median, 16.9 s worst | 33.0 s median, 49.2 s worst | 3.7 s median, 5.3 s at p90 |

- **Plain is ruled out.** About four minutes from asleep to the first answer cannot be hidden by a pre-warm. One start was enough to show this. A second plain start failed for a test reason, fixed below, and was not rerun, to save money.
- **The snapshot cuts the wake-up 13 times,** to about 17 seconds. Modal's log shows the restore itself, and vLLM taking 2.2 seconds to move the weights back to the GPU.
- **Every first answer costs about 12 seconds more than a warm one,** after both plain and snapshot starts. The logs do not say why. Lazy loading of GPU kernels on first use is the likely cause. It is not yet confirmed.
- **Warm answers are fast enough.** One warm answer out of 100 took 28 seconds, with nothing in the logs to explain it.
- **The answers are fluent Cebuano.** Their lengths match the eval run.

**Against the rule.** Cold to first answer takes 33 seconds typically and up to 49. If the app pre-warms when a user selects Cebuano, the user would need to spend that long before pressing Compare for the answer to fit in 12 seconds. So the rule is not met as written. Even if the first-answer cost were removed, a cold start would still take about 21 seconds, so a pre-warm would need a head start of about 10 seconds.

**Options.**

1. **Let the challenger's card arrive late.** The app shows the other answers at once and fills in the challenger's when it is ready, at up to about 50 seconds on a cold start. A vote counts only when both answers were shown. This is a change in the app, which is decided there.
2. **Keep the model awake during a session.** A few minutes of idle time after each request make later comparisons in the same visit warm, at the price of GPU time while idle.
3. **Find and remove the first-answer cost,** for example by loading every GPU kernel before the snapshot is taken. A retest costs about $0.50.
4. **The offline fallback in plan section 9.** It costs nothing ongoing, but the "ran it live" claim comes off the resume line.
5. **Keep a container warm through set hours.** About $0.90 an hour, so about $55 a month for two hours a day. Ruled out on cost.

**Retest after removing the first-answer cost.** The warm-up before the snapshot now sends requests shaped like the app's, with the same prompt, sampling settings and lengths, and every GPU kernel loads at start (`CUDA_MODULE_LOADING=EAGER`). The first try was cut short when this machine slept. Its container logs showed vLLM waking in 1.6 to 1.9 seconds, and answers after that at normal speed. The second try ran four starts. Start 1 made the new snapshot, and starts 2 to 4 restored it:

| Start | Ready | First answer | Warm answers |
|---|---|---|---|
| 1, making the snapshot | 273 s | 4.8 s | 2.1 to 5.6 s |
| 2, restored | 32.8 s | 4.9 s | 2.1 to 5.4 s |
| 3, restored | 23.8 s | 6.4 s | 2.1 to 6.0 s |
| 4, restored | 30.8 s | 6.6 s | 3.2 to 27.9 s |

- **The first answer is now as fast as the rest,** at about 5 to 7 seconds against 16 before. Which of the two changes fixed it is not separated.
- **Restoring now takes most of the time,** at 24 to 33 seconds in this run against 15 to 34 in the first. So a cold request still takes about 30 to 40 seconds, and the 12-second rule is still not met without options 1 and 2.
- **Two reliability faults remain.** One answer in about 50 took 28 seconds, as in the first run. A fifth start lost its first request when the server disconnected, as a plain start had earlier, even with the settle wait. The app must treat a failed or very late challenger answer as a missing card, and may retry once on a dropped connection.

**Live cost changes.** Each start keeps the container up for its wake-up and answers, plus its idle window. The snapshot class requests 32 GB of memory, enough to hold the sleeping weights, and Modal bills that while the container is up. At $1.19 an hour, a cold visit with a 60-second idle window costs about 3 cents, so 5 visits a day is about $5 a month and the 50-a-day cap about $48. The plan's estimate of $2 to $20 assumed 60 seconds awake per request, and it is replaced by these figures once an option is chosen.

**What Modal really bills.** Modal's billing report showed that the eval tracker undercounted. It counted only timed GPU work, not the container's start, CPU or memory. The first two Modal evals cost $0.17 and $0.15, not $0.13 each. Rates are now taken from `modal billing rates`: L4 $0.74 an hour, CPU $0.0473 per core-hour and memory $0.008 per GiB-hour. Timed GPU seconds are charged at 1.45 times the L4 rate, which covers the gap seen on both runs. The published figures are corrected. This test's serving costs are estimated from the time each container was up, at the full rate for its GPU, CPU and memory.

**Other findings.**

- **The sampler setting.** vLLM's server picked FlashInfer's sampler, which compiles itself on first use and needs `nvcc`. The image does not have it, so the first request failed. The PyTorch sampler is now set.
- **The stop step.** `modal app stop` needs `--yes` when run from a script. Without it, the test did not stop the app after its first run.
- **The settle wait.** A stopping container leaves Modal's container list before it stops answering. A wake-up that reached it looked ready, then lost the next request. The test now waits 30 seconds after the list is empty.
- **Endpoint security.** The snapshot needs vLLM's development routes, including sleep and wake. vLLM protects only the `/v1` routes with its key, so anyone with the URL could call those routes. Before going live, the endpoint goes behind Modal's proxy authentication, or the routes are blocked.

**Cost of the test.** $0.96 in Modal's billing report on the day for both runs and the retest, within the $3 approved.
