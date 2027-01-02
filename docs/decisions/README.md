# Decision log

One short file per decision, so a reader can see the reasoning as well as the outcome.

| # | Decision | Status |
|---|---|---|
| [0001](0001-python-pipeline.md) | Python pipeline, generated TypeScript client | Accepted |
| [0002](0002-license.md) | Apache 2.0 | Accepted |
| [0003](0003-no-data-in-repo.md) | No user data or corpora in the repo | Accepted |
| [0004](0004-first-language-pair.md) | English to Cebuano first | Accepted |
| [0005](0005-serving-after-serverless-lora.md) | Scale-to-zero GPU for capped live serving | Accepted, pending M4 test; changed by 0008, 0009 and 0011 |
| [0006](0006-leakage-threshold.md) | Near-duplicate threshold of 0.6 | Accepted |
| [0007](0007-rater-app.md) | Native-speaker rater app, with a spreadsheet first | Accepted; app moved to M7 by 0018 |
| [0008](0008-continuous-loop.md) | Keep the loop running after launch | Accepted |
| [0009](0009-real-user-text.md) | Keep real user text from raters and undisclosed providers | Accepted |
| [0010](0010-evaluation-harness.md) | How the evaluation harness runs | Accepted |
| [0011](0011-base-model-checks.md) | Base model checks: L4 tier, Qwen3.5 9B chosen | Accepted, confirmed by both human rounds |
| [0012](0012-dataset-builds.md) | How training datasets are built | Accepted |
| [0013](0013-registry-and-run-configs.md) | Model registry and run configs | Accepted |
| [0014](0014-training-on-together.md) | Training on Together | Accepted |
| [0015](0015-public-parallel-text.md) | Public parallel text for the first training data | Accepted |
| [0016](0016-offline-eval-on-modal.md) | Evaluate trained models on Modal; first result a tie | Accepted |
| [0017](0017-synthetic-teacher-pairs.md) | Synthetic pairs: DeepSeek teaches, from Wikinews and Tatoeba text; the first model trained on them gains 8.5 chrF++ | Accepted |
| [0018](0018-integration-before-rater-app.md) | Live integration and the automated loop before the rater app | Accepted |
| [0019](0019-promotion-gate.md) | How the promotion gate decides; the first model passed | Accepted |
| [0020](0020-cold-start-test.md) | Cold-start test: Modal with GPU snapshots; the 12-second rule not met as written; Modal's real bill | Accepted; options 1 to 3 chosen |
| [0021](0021-house-model-in-the-app.md) | How the app shows a model that wakes slowly | Accepted; live since 2026-12-25 |
| [0022](0022-one-gpu-many-adapters.md) | One GPU can serve many languages' adapters: same quality, about twice as slow per answer | Accepted as the way to add languages; built in 0025 step 4, used from the second live language |
| [0023](0023-automated-cycle.md) | The automated cycle, and an audit after release | Accepted |
| [0024](0024-the-cycle-on-modal.md) | The cycle runs on Modal, once a day | Accepted |
| [0025](0025-many-languages.md) | Many languages, limited only by native speakers: languages as config, the rater app first, one endpoint for all | Accepted; steps 1 to 4 built and live, step 5's picks built |
| [0026](0026-keeping-speakers.md) | Keeping speakers: work that never runs out, progress they can see, email sign-in, and admins for each language | Accepted; steps 1 and 2 built |
