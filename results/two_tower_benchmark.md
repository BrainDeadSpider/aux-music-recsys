# AUX — Two-Tower Retrieval & Real Audio Conditioning Benchmark

## 1. Audio Feature Enrichment (Real Spotify Open Catalog + Leak-Free Imputation)
- **Catalogue:** `132,079` tracks (`data/processed/audio.parquet`).
- **Real Spotify Matches:** `29,171` / `132,079` (**22.1%**: `14,650` exact URI ID + `14,521` normalized title+artist).
- **Imputed remainder:** `102,908` tracks via Ridge on training-only TF-IDF metadata (`audio_source='imputed'`; 5-fold CV R²: year=0.567, loudness=0.555, energy=0.527, acousticness=0.504, instrumentalness=0.480).

## 2. Leave-Last-N Strong-Generalisation Benchmark (5,000 Held-Out Playlists)
| Model | Recall@50 | NDCG@50 | R-precision | Coverage@50 | Novelty | Fit (s) | ms/pl | Lift vs Popularity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| popularity (prev) | 0.0253 | 0.0181 | 0.0090 | 0.001 | 10.96 | — | — | — |
| artist-popularity (prev) | 0.0933 | 0.0673 | 0.0374 | 0.194 | 13.55 | — | — | +268.7% |
| ALS (prev, 96d) | 0.1643 | 0.1172 | 0.0634 | 0.100 | 13.34 | 12.5 | — | +549.4% |
| item-item CF (prev) | 0.1657 | 0.1226 | 0.0702 | 0.127 | 12.89 | 29.7 | — | +555.3% |
| hybrid CF+ALS (prev) | 0.1742 | 0.1275 | 0.0722 | 0.115 | 12.95 | — | — | +588.5% |
| **two-tower (ID+artist)** | **0.1747** | 0.1270 | 0.0715 | **0.246** | 13.96 | 244.2 | 2.02 | **+590.5%** |
| **two-tower + audio** | **0.1759** | 0.1268 | 0.0707 | **0.246** | 13.96 | 227.1 | 1.94 | **+595.3%** |

## 3. Live Audio-Conditioned Conversational Filter Verification (OpenAI `gpt-5.6-luna`)
- **Query:** `upbeat 90s rock workout high energy` → mean energy `0.861`, years `[1990, 1999]`, top-3: Until It Sleeps — Metallica (y=1996, e=0.92); Somebody Someone — Korn (y=1999, e=0.71); This Love — Pantera (y=1992, e=0.73)
- **Query:** `calm acoustic instrumental study music` → mean energy `0.205`, years `[1997, 2014]`, top-3: Clocks - Coldplay — Eklipse (y=2009, e=0.23); Pachelbel - Canon , Classical Music to Study — Calm Music for Studying (y=2003, e=0.27); Stairway To Heaven — Rodrigo y Gabriela (y=2006, e=0.51)
- **Query:** `chill late night indie acoustic` → mean energy `0.513`, years `[2005, 2016]`, top-3: Marrow (Late Night Tape Version) — Ezra Vine (y=2009, e=0.50); Bonobo Late Night Tales Continuous Mix — Late Night Tales (y=2010, e=0.51); Runaway — Late Night Alumni (y=2008, e=0.55)
