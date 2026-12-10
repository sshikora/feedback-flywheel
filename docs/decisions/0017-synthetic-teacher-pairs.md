# 0017: Synthetic pairs: the teacher and the English text

**Status:** Accepted, 2026-11-12. Source text is loaded. Updated 2026-11-19: the teacher step is built. Updated 2026-11-20: the teacher is called on DeepSeek's own API, not through OpenRouter, and both draws are translated. Updated 2026-12-03: the native speaker scored a sample, and the teacher passes. Updated 2026-12-05: the first model trained on the pairs beats its base by 8.5 chrF++.

**Context.** The first trained model tied with its base, as expected from 1,781 corpus pairs (`0016`). The volume has to come from synthetic pairs, plan step 3, which needs two things: a teacher model whose terms allow training on its output, and English text we may use. `0011` left open whether answers written by Gemini may train.

**The teacher.** The three strongest models in the M2 baseline, checked on 2026-11-12:

| Model | chrF++ (M2) | May its output train our model? |
|---|---|---|
| Gemini 3.8 Flash | 61.7 | Not safely. Google's API terms say "You may not use the Services to develop models that compete with the Services." "Compete" is not defined, and a Cebuano translation model could count. |
| DeepSeek V4.1 Flash | 60.2 | Yes. DeepSeek's API terms say inputs and outputs may be used for "training other models (such as model distillation)", and assign outputs to the user. The weights are MIT. |
| Gemma 4 31B | 59.7 | Yes. The weights are Apache 2.0 and the model card puts no limit on outputs. None of its OpenRouter providers is Google, so Google's API terms do not apply. |

**The English text.** The teacher translates English sentences. The text must allow derived works, commercially, without a share-alike licence that would bind the dataset.

| Source | Licence | Verdict |
|---|---|---|
| English Wikinews | CC BY 2.5, and CC BY 4.0 from 2024-12-16 on. Text from before 2005-09-25 is in the public domain | Yes. A third of FLORES is Wikinews, so this is the closest legal match to the benchmark's news domain. The site went read-only in May 2026, so the dump is fixed. |
| Tatoeba English | CC BY 2.0 FR | Yes. Short everyday sentences, like the app's inputs, which are at most 300 characters. |
| Wikipedia, Wikivoyage | CC BY-SA 4.0 | No: share-alike would carry to the dataset. |
| Voice of America | Public domain for VOA's own text | No: its pages mix in AP, Reuters and AFP copy, which is not free and is not marked reliably. |

**Decision.**

- **DeepSeek V4.1 Flash is the teacher.** It is 1.5 chrF++ behind Gemini and its terms allow exactly this use. About $0.35 for 10,000 sentences.
- **Gemma 4 31B is a second teacher** for preference pairs, so DPO has two answers to choose between. Only full-precision providers are used, because its OpenRouter providers differ in quantization.
- **Gemini never writes a training target.** This settles `0011`'s open question for votes too: a dataset config lists Gemini models in `exclude_models`, so a vote for a Gemini answer does not train. Gemini stays in evaluation.
- **The Claude judge evaluates and does not label.** Anthropic's commercial terms (section D.4) bar accessing the services "to build a competing product or service, including to train competing AI models". So, by the same rule as for Gemini, judge verdicts do not rank training pairs. Plan step 3 ranked teacher answers with chrF++ and the judge, but new source text has no reference for chrF++. How DPO pairs are ranked is decided with the first DPO run.
- **Load Wikinews and Tatoeba English** with `flywheel ingest source <name>`. Each download is pinned by sha256 and read without extracting it, as the corpora in `0015` are. A source sentence is stored as a `SourceText`, not an event: it becomes a training pair only once a teacher translates it.
- **Only published Wikinews articles.** Drafts never passed review and may hold pasted text, so an article needs the `{{publish}}` template. Markup, lists, footnotes and the sources section are removed, and paragraphs are split into sentences.
- **Keep sentences the app could receive.** A sentence is kept at 30 to 300 characters for Wikinews and 10 to 300 for Tatoeba. It must start with a capital or digit, end with a full stop, question or exclamation mark, and have balanced quotes, which drops sentences cut out of a longer quotation. Exact duplicates are dropped.
- **Leave FLORES's own articles out.** The FLORES archive lists the page behind every sentence. The 207 Wikinews articles among them are skipped whole, before the sentence-level leak check runs as well.
- **Draw a sample at load.** The stored file is exactly what goes to the teacher. Sentences are ordered by a seeded hash of their text, so the draw does not depend on file order, and a larger draw keeps every sentence of a smaller one. At most two come from any one article, to spread the sample over more stories.

**First load, 5,000 sentences from each source.**

| | Wikinews | Tatoeba |
|---|---|---|
| Fit to translate | 263,853 | 2,073,079 |
| FLORES articles skipped | 201 of 207. The other 6 are unpublished, so skipped anyway | |
| Drawn sentences that leaked into FLORES | 0 | 0 |
| Mean length | 128 characters | 39 characters |
| Articles drawn from | 4,306 | |

Both checks earn their place. Without skipping articles, about 640 Wikinews sentences match FLORES text, from 196 of its 207 articles. 614 of them are in those articles, and the other 27 are in other articles that repeat the same story, which only the sentence check catches.

Wikinews drops most for unbalanced quotes, 23,050 sentences, nearly all cut from quotations that run over several sentences. Tatoeba drops 63,229 exact duplicates.

**The teacher step, 2026-11-19.**

- **`flywheel ingest teacher <source>` translates a stored draw.** Without `--yes` it only prints an upper bound on the cost, at DeepSeek's peak rate. Off-peak hours cost half. It refuses to start a run whose bound passes `--max-cost-usd`.
- **Requests go to DeepSeek's own API, not through OpenRouter.** The first plan pinned OpenRouter to its `deepseek` provider with no fallback. OpenRouter refused: the account's privacy setting blocks providers that may train on paid prompts, and DeepSeek is one. That setting protects the app's real user text, so it stays, and the teacher calls DeepSeek directly with its own key, `DEEPSEEK_API_KEY`. No other host's terms apply. The app's zero-retention routing does not apply here either, because the text is public.
- **DeepSeek's API reports tokens, not cost,** so the cost is worked out from its price list: $0.30 per million input tokens, $0.006 per million cached input tokens and $1.20 per million output tokens at peak, and half that off-peak. Peak is 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays. A request that starts or ends in peak hours is charged at peak, and Chinese public holidays, which DeepSeek bills off-peak, are charged at peak too, so the recorded spend errs high. The API names the model `deepseek-flash`, which served V4.1 Flash 1017 on 2026-11-20. Thinking is turned off, as in the M2 baseline.
- **The prompt is the app's,** with English named as the source, so the model learns from what the app sends.
- **Answers are stored as they arrive.** A rerun asks only for what is missing or failed.
- **An answer becomes a synthetic event** with a new signal kind, `teacher`, because `reference` means a human translation. It is not a vote, so vote statistics leave it out. Curation's spam, dedupe and leak checks apply to it as to any event.
- **A sentence that already has a human translation is skipped,** so the teacher never competes with a person. Two Tatoeba sentences in the first draw are skipped.
- **Data cards credit both sides.** Each teacher source lists the source text's licence and attribution, and names the teacher.

**First translation, 2026-11-20.**

| | Wikinews | Tatoeba |
|---|---|---|
| Sentences sent | 5,000 | 4,998 |
| Failed | 0 | 0 |
| Cost | $0.35 | $0.15 |
| Dropped by curation as spam | 9 | 3 |
| Training pairs after curation | 4,499 | 4,444 |

Most of the run fell in peak hours. About one answer in a thousand is broken, in four ways, read by hand:

- **A Chinese word inside the Cebuano,** such as "ang mga进球" for "goals", and one answer wholly in Chinese. A new spam rule, `foreign_script`, drops an answer with Chinese, Japanese or Korean script its input does not have. It drops 8 answers, and no human pair.
- **Left in English,** 3 answers. The existing `untranslated` rule drops them.
- **Cut short,** "Human lang" for a 230-character sentence. The existing length rule drops it.
- **A refusal,** "Please write the answer here." read as a request with no text. One pair in 10,000 is left in.

A crude count of Tagalog words found nothing: the hits were words Cebuano shares, such as "niya". Three Wikinews sentences held an IP address or a phone number. Storage redacted them to placeholders on both sides, which is harmless.

Curation holds 10% of inputs out, as for any source, so 1,025 teacher pairs are held out. 98 train pairs, counting all sources, are dropped as near duplicates of held-out text.

**A native speaker checks a sample before training.** `flywheel rate sample --round m3-t1` writes a blind sheet in the M2 format: 50 curated training pairs from each source, 6 human Tatoeba pairs that should score well, and 6 teacher answers placed under another sentence, which should score badly. The good checks come from Tatoeba, because translatewiki's short interface strings would stand out. The scored sheet comes back through `flywheel rate import`. The human pairs also give a rough blind comparison of the teacher with people.

**The speaker's check, round m3-t1, 2026-12-03.** The same native speaker as round m2-a, `speaker-1`, scored all 112 rows. All 12 hidden checks passed: the human pairs scored 4.8 for adequacy, and every mismatched answer scored 1.

| | Pairs | Adequacy | Fluency | Scored 4 or 5 |
|---|---|---|---|---|
| All teacher pairs | 100 | 4.73 [4.60, 4.84] | 4.74 [4.62, 4.84] | 94% |
| Wikinews | 50 | 4.84 [4.72, 4.94] | 4.84 [4.72, 4.94] | 98% |
| Tatoeba | 50 | 4.62 [4.40, 4.82] | 4.64 [4.44, 4.82] | 90% |

Intervals are 95% bootstrap intervals over pairs. The teacher scores as well on this text as Gemini 3.8 Flash and Gemma 4 26B did on FLORES in round m2-a, 4.68 and 4.64 for adequacy. The text differs, so this is a rough comparison, not a ranking.

The six answers below 4 are all short, and five are from Tatoeba. Short everyday English leans on idiom and tense more than news does. Examples:

- "Tom began to feel hot under the collar" was translated word for word, as warmth in his heart. Adequacy 2.
- "I will follow Tom" became a command, "Sunda nako si Tom". Adequacy 3.
- "How long does it take to get from here to the station?" became a clause, not a question. Adequacy 3.

None of these is a pattern curation could filter. At about one weak answer in seventeen, they stay in the training set.

**The first model trained on them, 2026-12-05.** `qwen3.5-9b-sft-teacher-1` is Qwen3.5 9B with LoRA SFT on snapshot `df528776a22a`: the 8,943 teacher pairs and the 1,781 human pairs from the first run. Every setting matches the first run, `qwen3.5-9b-sft-opus-1`, so the data is the only change. It was evaluated against its base as in `0016`, both on Modal, on all 1,012 FLORES devtest sentences. Neither model failed a sentence.

| | Corpus pairs only (`0016`) | With teacher pairs | 95% range |
|---|---|---|---|
| chrF++, trained model | 46.10 | 54.28 | 53.65 to 54.92 |
| chrF++, base model | 45.76 | 45.79 | 45.24 to 46.39 |
| chrF++ gain | +0.35, a tie | +8.49 | +7.99 to +9.03 |
| Judge win rate, 200 sentences in both orders | 50.2%, a tie | 85.8% | 81.0% to 90.2% |

- **The teacher pairs did what the corpus pairs could not.** The first run's gain was within noise. This one's range starts near 8 points.
- **The answers did not grow or shrink to win.** Trained answers average 156 characters, the base 154 and the references 157.
- **The base's errors are the ones a speaker would notice.** It leaves English words half translated, such as "pagtambok sa eartquake", and changes meaning, such as people who "lived" in Rome for a funeral. The trained model writes "Ang linog miigo" and has them travel there.
- **The model closes about half the gap to the teacher.** DeepSeek V4.1 Flash scored 60.2 in the M2 baseline, so a 9B model still has room. DPO and votes are the next steps.
- **No leak explains it.** The source text skips FLORES's own articles, and curation drops any pair near a FLORES sentence.
- **Costs:** teacher translation $0.50, training $4.00, Modal $0.17 for both models as billed (the tracker said $0.13 before it counted CPU, memory and container starts, see `0020`), and the judge at batch prices on 198k input and 13k output tokens.

The gate in the run config is partly met. The chrF++ gain is beyond its range and the judge win rate is above 55%. The guard set and the human check are not built until M4, so the model stays a candidate.

**Consequences.** The pairs train well. Every data card already shows the human and synthetic share.

Tatoeba's English has a house style: 26% of the draw names Tom or Mary, and 7% uses one contributor's recurring names, such as Yanni and Ziri. Names pass through translation, so this skews little, but the share is worth capping if Tatoeba grows.

Both downloads are pinned to dated files. Wikimedia removes dated dumps after a few months, so a fresh clone will need a new pin then. A cached file keeps working.

**Sources.**

- [Gemini API additional terms](https://ai.google.dev/gemini-api/terms)
- [DeepSeek Open Platform terms of service](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html) and [terms of use](https://cdn.deepseek.com/policies/en-US/deepseek-terms-of-use.html)
- [DeepSeek API models and pricing](https://api-docs.deepseek.com/quick_start/pricing/)
- [DeepSeek V4.1 Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and [Gemma 4 31B model card](https://huggingface.co/google/gemma-4-31b-it)
- [OpenRouter terms of service](https://openrouter.ai/terms)
- [Anthropic commercial terms](https://www.anthropic.com/legal/commercial-terms)
- [Wikinews licence update](https://meta.wikimedia.org/wiki/Requests_for_comment/Update_standard_license_for_Wikinews) and [the Signpost on Wikinews closing](https://signpost.news/2026-05-22/Special_report)
- [English Wikinews dump, 2026-11-01](https://dumps.wikimedia.org/enwikinews/20261101/)
- [Tatoeba: terms of use](https://tatoeba.org/eng/terms_of_use), and its [English sentences through OPUS](https://object.pouta.csc.fi/OPUS-Tatoeba/v2026-07-08/mono/en.txt.gz)
- [Wikivoyage copyleft](https://en.wikivoyage.org/wiki/Wikivoyage:Copyleft) and [VOA terms of use](https://www.voanews.com/terms-use-and-privacy-notice)
- [FLORES repository](https://github.com/openlanguagedata/flores)
