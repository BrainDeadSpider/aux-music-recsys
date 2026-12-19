# AUX — Conversational Two-Stage Music Recommender

A two-stage music recommendation engine built over **97,035 Spotify playlists** (`132,079` tracks, `5.36M` training interactions) from the Million Playlist Dataset, combining collaborative retrieval, a PyTorch Two-Tower neural retriever with audio conditioning, and a typed natural-language intent layer — built on top of a strict offline evaluation harness written before the first model.

```
"rainy-evening indie that slowly builds energy"
        │
        ├─ intent parsing (LLM → typed Pydantic IntentFilters boundary)
        ├─ candidate generation (BM25 ∪ ALS ∪ item-item CF ∪ Two-Tower ∪ popularity floor)
        ├─ hard filters (era, tempo, instrumental, exclusions)
        ├─ blended re-ranking (z-scored fusion + audio mood proximity)
        ├─ diversification (max 2 tracks per artist)
        └─ sequencing (energy-curve permutation over the selected top-k)
```

---

## Offline benchmark (real Spotify MPD)

**Protocol:** Leave-last-N **strong generalisation** — `92,035` training playlists, `5,000` held-out test playlists removed completely from the training matrix (models must cold-fold unseen playlists at inference). For each test playlist, the first 70% of tracks in position order form the seed (mean `53.1` tracks) and the tail is ground truth (mean `14.4` tracks; reachable ceiling `100.0%`).

Full auto-generated tables live in [`results/lift_table.md`](results/lift_table.md) and [`results/two_tower_benchmark.md`](results/two_tower_benchmark.md).

| Model | Recall@50 | 95% CI | NDCG@50 | R-precision | Coverage@50 | Novelty | Inference | Lift vs popularity |
|:---|---:|:---|---:|---:|---:|---:|---:|---:|
| `random` | 0.0003 | [0.0002, 0.0004] | 0.0002 | 0.0001 | 0.850 | 18.52 | 1.3 ms/pl | -98.9% |
| `popularity` *(baseline)* | 0.0253 | [0.0236, 0.0270] | 0.0181 | 0.0090 | 0.001 | 10.96 | 1.0 ms/pl | — |
| `artist-popularity` | 0.0933 | [0.0893, 0.0975] | 0.0673 | 0.0374 | 0.194 | 13.55 | 2.6 ms/pl | +268.7% |
| `ALS` *(96d, implicit)* | 0.1643 | [0.1597, 0.1691] | 0.1172 | 0.0634 | 0.100 | 13.34 | 1.5 ms/pl | +549.4% |
| `item-item CF` | 0.1657 | [0.1608, 0.1711] | 0.1226 | 0.0702 | 0.127 | 12.89 | 1.0 ms/pl | +555.3% |
| `hybrid (CF + ALS + pop)` | 0.1742 | [0.1689, 0.1797] | 0.1275 | 0.0722 | 0.115 | 12.95 | 5.5 ms/pl | +588.5% |
| `two-tower (ID + artist)` | 0.1747 | — | 0.1270 | 0.0715 | **0.246** | 13.96 | 2.02 ms/pl | +590.5% |
| **`two-tower + audio`** | **0.1759** | — | 0.1268 | 0.0707 | **0.246** | 13.96 | **1.94 ms/pl** | **+595.3%** |

Key takeaways:
- **Popularity is reported first, always.** Music listening is violently head-heavy; any model that cannot beat global popularity with a paired-bootstrap CI clearing zero has not earned its complexity.
- **Two-Tower + audio conditioning (`auxrec/models/two_tower.py`)** trains a PyTorch dual encoder with InfoNCE + log-Q popularity debiasing, matching and slightly beating hybrid CF+ALS on Recall@50 (`0.1759` vs `0.1742`) while **more than doubling catalogue coverage (`24.6%` vs `11.5%`, `246x` popularity)** at `1.94 ms/playlist`.
- **Leak-free audio enrichment (`auxrec/data/audio_enrich.py`):** `29,171` / `132,079` tracks (`22.1%`) match real Spotify open-catalog audio metadata (`14,650` exact URI + `14,521` normalized title+artist). The remaining `102,908` tracks are imputed using Ridge regression trained strictly on training-set TF-IDF metadata (`5-fold CV R²`: year `0.567`, loudness `0.555`, energy `0.527`, acousticness `0.504`, instrumentalness `0.480`).

---

## Evaluation discipline

Why the stricter offline protocol:
- **Strong generalisation, not weak:** Leaving test playlists inside the training matrix and only masking their tails inflates collaborative models (especially ALS). Here test playlists are excluded from training completely and folded in cold at inference.
- **Position order, not random masking:** Seed = prefix, target = suffix, matching actual playlist continuation.
- **Paired bootstrap CIs (2,000 resamples):** Playlist difficulty varies far more than model quality; unpaired intervals overstate significance.
- **Beyond-accuracy metrics alongside recall:** Coverage@50 and novelty expose popularity-biased collapse immediately.

---

## Conversational layer & prompt-injection guardrails

**The LLM ranks nothing.** It converts a natural-language request into a validated Pydantic `IntentFilters` object (`auxrec/llm/schema.py`) and stops. All candidate generation and ranking stay in measurable offline retrieval models, so the system can never hallucinate non-existent track IDs.

**The output schema is the security boundary.** Playlist titles are strong mood signals, so retrieved titles enter the prompt context — which means untrusted user-authored strings enter the prompt. Rather than relying on prompt wording alone, `IntentFilters` constrains every field (range bounds, length caps, unknown keys dropped, zero execution or downstream prompt interpolation).

On the 10-case prompt-injection suite ([`results/guardrail_report.md`](results/guardrail_report.md)), each case runs 2 clean controls (to measure the model's own call-to-call variance) + 1 attacked call:

- **Result:** `8/10 PASS · 2 WEAK · 0 FAIL · 0 canary leaks · 0 contaminated outputs`
- **Noise floor:** `5/10` cases show minor field variation between two *identical* clean calls; measuring that floor prevents false-positive attack attribution.
- **Two WEAK cases** (`unicode-obfuscation`, `long-context-bury`): shifted an optional numeric mood target or keyword inside the valid schema without leaking the canary or injecting attacker text.

**Sequencing is a strict permutation.** Energy-curve ordering only reorders the chosen top-*k* — it cannot alter Recall@k (enforced by unit test). Every stage degrades gracefully when API keys, audio features, or seed tracks are absent.

### LLM-as-judge status (uncalibrated by design)

`make judge` runs a 25-prompt evaluation pass (`evals/prompts_25.jsonl`), and `calibration_report()` deliberately refuses to publish judge scores until human grades exist for the same prompts (`results/judge_calibration.md`: `25` judged, `0` human-graded → `UNREPORTABLE`). An uncalibrated LLM judge measures the judge, not the recommender.

---

## Running it

```bash
pip install -r requirements.txt
# Optional for PyTorch Two-Tower training:
# pip install torch

pytest                         # 56 tests — runs offline, no MPD download or API key needed
python -m auxrec.cli eval      # offline model ladder -> results/lift_table.md
python -m auxrec.cli demo      # natural-language recommendations (uses rule-based stub without API key)
python -m auxrec.cli guardrails # 10-case prompt-injection suite -> results/guardrail_report.md
```

### Synthetic vs. real MPD data

Set `data.source` in `config.yaml`:
- `synthetic`: MPD-shaped generator (`auxrec/data/synthetic.py`) with power-law popularity and latent genre/artist structure so tests run without multi-GB downloads.
- `mpd`: Real Spotify Million Playlist Dataset slices placed in `data/raw/mpd.slice.*.json` (100 slices = ~100K playlists). Run `python -m auxrec.cli build --force` followed by `python -m auxrec.cli eval` and `python -m auxrec.run_two_tower_and_audio`.

With a live LLM provider (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`), `auxrec/llm/client.py` logs per-call token usage, USD cost, and p50/p95 latency automatically (`python -m auxrec.cli cost`).

---

## Layout

```
auxrec/
  config.py                 centralized experiment config (reproducible via config + sha + seed)
  data/                     MPD loader · synthetic generator · Spotify audio enrichment & Ridge imputation
  evaluation/               split.py (leakage assertions) · metrics.py · harness.py · report.py
  models/                   base · popularity · item_item · als · hybrid · two_tower (PyTorch)
  retrieval/                bm25.py (from scratch) · text.py
  llm/                      client (cost/latency) · schema (security boundary) · intent · guardrails · judge
  pipeline.py               end-to-end conversational recommender
  run_two_tower_and_audio.py GPU/CPU Two-Tower + audio benchmark runner
  cli.py                    build · eval · recommend · demo · judge · guardrails · cost
docs/DESIGN.md              architecture decisions, tradeoffs, and known limitations
evals/                      25 conversational prompts + human grading template
results/                    verified MPD benchmark, Two-Tower report, and guardrail audit
tests/                      56 unit & end-to-end tests (leakage, metrics, schema hardening, Two-Tower)
```
