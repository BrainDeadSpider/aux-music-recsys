### Offline results — every model against the same baseline

> Spotify **Million Playlist Dataset** (Kaggle mirror of the AIcrowd release; the official download closed). Real playlists, real co-listening structure.

**Protocol** · leave-last-N, strong generalisation (test playlists absent from train) · 92.0K train playlists, 5.0K held out, 132.1K tracks, 5.4M training interactions.  
Seed = first 70% of each playlist in position order (mean 53.1 tracks); ground truth = the tail (mean 14.4 tracks).  
**Reachable ceiling 100.0%** — the share of held-out tracks that occur at all in the training matrix. No collaborative model can exceed it, so read Recall@50 against this, not against 100%.

| Model | Recall@50 | 95% CI | NDCG@50 | R-precision | Coverage@50 | Novelty | Lift vs popularity | Significant? |
|---|---|---|---|---|---|---|---|---|
| random | 0.0003 | [0.0002, 0.0004] | 0.0002 | 0.0001 | 0.850 | 18.52 | -98.9% (-2.50 pts) | yes — **worse** |
| popularity | 0.0253 | [0.0236, 0.0270] | 0.0181 | 0.0090 | 0.001 | 10.96 | — (baseline) | — |
| artist-popularity | 0.0933 | [0.0893, 0.0975] | 0.0673 | 0.0374 | 0.194 | 13.55 | +268.7% (+6.80 pts) | yes — better |
| item-item CF | 0.1657 | [0.1608, 0.1711] | 0.1226 | 0.0702 | 0.127 | 12.89 | +555.3% (+14.05 pts) | yes — better |
| ALS | 0.1643 | [0.1597, 0.1691] | 0.1172 | 0.0634 | 0.100 | 13.34 | +549.4% (+13.90 pts) | yes — better |
| hybrid (ALS + item-item + pop) | 0.1742 | [0.1689, 0.1797] | 0.1275 | 0.0722 | 0.115 | 12.95 | +588.5% (+14.89 pts) | yes — better |

**Cost of serving** (offline scoring, single CPU process)

| Model | fit time | inference |
|---|---|---|
| random | 0.0s | 1.3 ms/playlist |
| popularity | 0.0s | 1.0 ms/playlist |
| artist-popularity | 0.0s | 2.6 ms/playlist |
| item-item CF | 29.7s | 1.0 ms/playlist |
| ALS | 12.5s | 1.5 ms/playlist |
| hybrid (ALS + item-item + pop) | 0.0s | 5.5 ms/playlist |

*Confidence intervals are percentile bootstraps over held-out playlists (2000 resamples). The lift column is a **paired** bootstrap on the same playlists — an unpaired comparison would overstate confidence because playlist difficulty varies far more than the models do.*
