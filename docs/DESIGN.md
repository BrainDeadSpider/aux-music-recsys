# DESIGN NOTE — AUX

One page on what was built, what was refused, and what would come next.

---

## The problem

Given a playlist prefix and/or a natural-language request, return tracks that
plausibly continue it — and be able to prove, offline, that the result beats the
free alternative.

## The architecture, and why it has two stages

```
candidate generation  (cheap, high recall, ~1,500 items)
        ↓
blended re-ranking    (expensive, high precision, on the pool only)
```

Scoring 300,000 tracks per request with the full blend is unaffordable; scoring
1,500 is free. Every production recommender converges on this shape. Candidate
generation is a union of sources — ALS neighbours from the folded-in playlist
vector, item-item CF neighbours of the seed tracks, BM25 hits when there's a text
query, and a popularity floor so the pool is never empty for a cold request.

Re-ranking **z-scores each source within the pool before blending**. This matters
more than the weights do: raw ALS dot products, co-occurrence sums and BM25
scores live on incomparable scales, so summing them un-normalised silently hands
the decision to whichever source happens to have the largest variance.
Reciprocal-rank fusion is available as a magnitude-free alternative.

Weights are tuned on the **validation** split. Test is read once, at the end.

## The three decisions that carry the most weight

**1 · The evaluation harness was written before the first model.** Not a slogan —
`RandomRecommender` exists in `models/base.py` specifically as the harness's own
unit test, and it was the first thing the harness scored. If a harness is built
after the model, it tends to get built *around* the model.

**2 · Strong generalisation, not weak.** Held-out playlists are removed from the
training matrix entirely. It costs recall and it's the harder claim, which is the
point.

**3 · The LLM's output type is the security boundary.** Not input filtering — a
narrow typed output surface. Input filtering is an arms race; a schema is a wall.

## What was deliberately not built

| Not built | Why |
|---|---|
| **Sequential neural rankers (BERT4Rec / SASRec)** | Collaborative + Two-Tower retrieval already delivers strong recall and 24.6% coverage on single-node hardware; sequence-aware reranking over the candidate pool is the clear next step once offline order-sensitive evaluation is added. |
| **`sentence-transformers` embeddings** | Track titles are three words. A sentence transformer buys very little over TF-IDF on that, adds a model download and an inference cost, and the ALS/Two-Tower item representations already encode co-listening, which is what actually predicts continuation. |
| **Spark / Airflow** | 97K playlists is ~5.4M interactions. Single-node scipy and PyTorch is the right size. Spark earns its complexity somewhere north of "doesn't fit on one machine", which this doesn't. |
| **LangChain** | The entire LLM layer is ~400 lines of HTTP calls, `pydantic`, and retry logic. A framework here would add a dependency, hide the prompt, and make cost instrumentation harder in exchange for nothing. |
| **Fine-tuning** | The LLM is doing classification into a fixed schema at temperature 0. There's no behaviour to teach and the catalogue changes continuously. |
| **A web UI** | CLI and reproducible offline reports only. Keeping focus on the evaluation harness, retrieval models, and guardrail suite mattered more than frontend boilerplate. |
| **"Serves N users" claims** | It doesn't. It's an offline system with a CLI and measured single-process inference latencies. |

## Known limitations, stated before anyone asks

- **Cold items are collaboratively unreachable.** A track with zero training
  appearances has no factor. It's findable lexically, and the two-tower design
  is the real fix.
- **Offline ground truth rewards prediction, not discovery.** "What came next in
  this playlist" cannot measure whether a user would have *liked* something new.
  Coverage and novelty are reported as partial compensation, not a solution.
- **The LLM judge is currently uncalibrated (0 human grades).** `calibration_report()` refuses to report raw judge scores until human labels are supplied for the 25 eval prompts.
- **Item-item top-K was not swept.** 200 was chosen for memory. First thing I'd
  tune.
- **Audio features come from a public snapshot with an imperfect join.** `22.1%` (`29,171/132,079`) matched real Spotify metadata; the remainder are imputed via training-only TF-IDF Ridge regression (`audio_source='imputed'`). Spotify deprecated the audio-features endpoint for new apps in November 2024, so snapshot + leak-free imputation is the informed choice — and mood filters degrade to no-ops if disabled.
- **Synthetic-data numbers are not results.** Every artifact generated from the
  synthetic source carries a warning banner so engineering smoke runs can never be confused with MPD benchmarks.

## What would come next, in order

1. **Sweep item-item top-K and the popularity-damping exponent** on validation.
   Cheapest available gain.
2. **Human calibration of the 25-prompt judge set** so conversational relevance scores can be reported with quadratic-weighted Cohen's κ.
3. **Sequence-aware modelling.** Playlists are ordered and current retrievers treat seeds as sets. A session-based model (GRU4Rec / SASRec) over the candidate pool would use the order signal currently discarded.
4. **An online test design**, written even if never run — user-level
   randomisation, saves-per-session primary, skip-rate guardrail, power/MDE and
   SRM up front.
