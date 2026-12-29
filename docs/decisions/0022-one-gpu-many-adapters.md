# 0022: One GPU can serve many languages' adapters

**Status:** Accepted as the way to add languages, 2026-12-15. Built into the live endpoint by `0025`, step 4: the endpoint serves the merged model while one language is live, and every language as an adapter from the second.

**Context.** Serving each language as its own merged model on its own GPU makes cost grow with the number of languages. Each trained model is the shared base, Qwen3.5 9B, plus a LoRA adapter. vLLM can serve many adapters on one copy of the base and choose one per request, so one GPU could serve every language. Two things were unknown. vLLM might not support adapters on Qwen3.5, whose layers mix attention with linear attention. And answers through an adapter might differ from the merged model's.

Per-token hosts were checked first. Fireworks serves your own adapters per token, but only on GLM 5.3 Flash, Kimi K3 and Muse Glimmer 30B, with at most 3 adapters per base for each account. CoreWeave says it serves your own LoRA weights, without saying on which bases. Neither page states how long request text is kept. Using either would mean retraining on another base and passing the gate again.

**How it was tested.** `flywheel serve test-adapters` serves the untrained base model with two adapters: the Cebuano model and the earlier human-pairs-only model, which stands in for a second language. Both adapters came from Together as adapters alone, at 693 MB each: rank 64, on every linear layer, including the linear-attention projections. The steps were:

- Each adapter translated the 100 human-rated FLORES sentences with a fixed seed. The result was compared with the merged model's saved answers on chrF++, paired by sentence.
- Ten answers were timed one at a time on one adapter. Ten more were timed alternating between the adapters.
- The snapshot version, with both adapters warmed up before the snapshot, was started cold three times. The first start made the snapshot.

The requests run from a small Modal container, because this laptop slept through two earlier attempts.

**Results.**

| | Result |
|---|---|
| vLLM 0.32 with adapters on Qwen3.5 | Works. Both loaded at start. |
| Cebuano adapter vs merged model | chrF++ 52.11 against 52.12. Difference −0.01 [−0.57, +0.54], a tie. |
| Human-pairs adapter vs merged model | chrF++ 43.14 against 43.52. Difference −0.37 [−0.92, +0.10], a tie. |
| Warm answer, same adapter | 7.1 s median, 10.4 s worst |
| Warm answer, alternating adapters | 7.1 s median, 10.5 s worst |
| Merged model, warm answer (`0020`) | 3.8 s median |
| Start with adapters, loading from the volume | 232 s and 377 s in two runs, against 221 s for the merged model |
| Snapshot with adapters, restored | 53 s and 21 s, then a first answer in 5.6 to 7.7 s |

- **Quality is unchanged.** Most of the sample answers saved with the results are word for word the same as the merged model's.
- **Switching adapters costs nothing measurable.**
- **Answers through an adapter take about twice as long.** The adapter is applied on every forward pass, and with CUDA graphs off on the L4 this costs about 3 seconds more per answer. That still fits the live design in `0021`, where the house model's card arrives when its answer does.
- **The two restores are too few to set a wake-up time.** One matched the merged model and one was slower. Modal says snapshot starts get faster over the first few.

**Decision.** New languages will be served as adapters on one shared base and GPU, not as merged models on GPUs of their own. Serving a language then costs nothing beyond the traffic it brings. Adding one costs about $5 in training and evaluation, plus a native speaker's time for the check and the gate. The live Cebuano endpoint moves to adapters when a second language is ready to go live. One language gains nothing from it, and its answers would be slower.

**Open questions, for that move:**

- How many adapters fit on the L4 at once. Each takes 693 MB at rank 64, so a smaller rank or fewer layers would fit more. Adapters beyond that number are swapped in from CPU memory, which was not tested.
- Whether training at a lower rank holds quality. This needs a new run and the gate.
- Whether turning CUDA graphs back on with adapters wins back the speed. Earlier they ran out of memory on the L4.
- Whether wake-up times settle once more starts have been made.

**Cost of the test.** About $0.69 on Modal as billed, within the $1 approved. A Modal image build failed on Modal's side once, and the laptop interrupted two attempts.
