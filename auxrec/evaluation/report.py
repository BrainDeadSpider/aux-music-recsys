"""Turn metric bundles into the artefact everything else quotes: the lift table.

The table is generated, never hand-typed.  A hand-typed results table is how a
number drifts from the run that produced it — and the drift is always upward.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from ..utils import ensure_dir, fmt_pct, human_int, write_json
from .metrics import MetricBundle, bootstrap_ci, paired_bootstrap_lift
from .split import Split


def lift_table(bundles: Sequence[MetricBundle], baseline_name: str,
               split: Split, primary_k: int = 50,
               dataset_note: str = "") -> str:
    base = next(b for b in bundles if b.name == baseline_name)
    mkey, nkey = f"recall@{primary_k}", f"ndcg@{primary_k}"

    lines: list[str] = []
    lines.append(f"### Offline results — every model against the same baseline\n")
    if dataset_note:
        lines.append(f"> {dataset_note}\n")
    st = split.stats
    lines.append(
        f"**Protocol** · {st['protocol']} · "
        f"{human_int(st['n_train_playlists'])} train playlists, "
        f"{human_int(st['n_test_playlists'])} held out, "
        f"{human_int(st['n_tracks'])} tracks, "
        f"{human_int(st['train_interactions'])} training interactions.  \n"
        f"Seed = first {100 * (1 - st['holdout_frac']):.0f}% of each playlist in position order "
        f"(mean {st['mean_seed_len']:.1f} tracks); ground truth = the tail "
        f"(mean {st['mean_target_len']:.1f} tracks).  \n"
        f"**Reachable ceiling {fmt_pct(st['reachable_ceiling'])}** — the share of held-out "
        f"tracks that occur at all in the training matrix. No collaborative model can "
        f"exceed it, so read Recall@{primary_k} against this, not against 100%.\n"
    )

    header = (f"| Model | Recall@{primary_k} | 95% CI | NDCG@{primary_k} | R-precision | "
              f"Coverage@{primary_k} | Novelty | Lift vs {baseline_name} | Significant? |")
    lines.append(header)
    lines.append("|" + "---|" * 9)

    for b in bundles:
        lo, hi = bootstrap_ci(b.per_playlist[mkey], seed=7)
        if b.name == baseline_name:
            lift_s, sig_s = "— (baseline)", "—"
        else:
            lp = paired_bootstrap_lift(b.per_playlist[mkey], base.per_playlist[mkey], seed=7)
            lift_s = (f"{lp['rel_lift'] * 100:+.1f}% "
                      f"({lp['abs_diff'] * 100:+.2f} pts)")
            if lp["significant"]:
                sig_s = "yes — better"
            elif lp["ci_high"] < 0:
                sig_s = "yes — **worse**"
            else:
                sig_s = (f"**inconclusive** (CI {lp['ci_low'] * 100:+.2f}…"
                         f"{lp['ci_high'] * 100:+.2f} pts straddles zero)")
        lines.append(
            f"| {b.name} | {b.aggregate[mkey]:.4f} | [{lo:.4f}, {hi:.4f}] | "
            f"{b.aggregate[nkey]:.4f} | {b.aggregate['r_precision']:.4f} | "
            f"{b.extras.get(f'coverage@{primary_k}', float('nan')):.3f} | "
            f"{b.extras.get(f'novelty@{primary_k}', float('nan')):.2f} | {lift_s} | {sig_s} |"
        )

    lines.append("")
    lines.append("**Cost of serving** (offline scoring, single CPU process)\n")
    lines.append("| Model | fit time | inference |")
    lines.append("|---|---|---|")
    for b in bundles:
        lines.append(f"| {b.name} | {b.timing.get('fit_seconds', 0):.1f}s | "
                     f"{b.timing.get('ms_per_playlist', 0):.1f} ms/playlist |")

    lines.append("")
    lines.append(
        "*Confidence intervals are percentile bootstraps over held-out playlists "
        "(2000 resamples). The lift column is a **paired** bootstrap on the same "
        "playlists — an unpaired comparison would overstate confidence because "
        "playlist difficulty varies far more than the models do.*"
    )
    return "\n".join(lines)


def write_results(bundles: Sequence[MetricBundle], baseline_name: str, split: Split,
                  out_dir: str | Path, primary_k: int = 50,
                  dataset_note: str = "", extra: dict | None = None) -> dict[str, Path]:
    d = ensure_dir(out_dir)
    md = lift_table(bundles, baseline_name, split, primary_k, dataset_note)
    (d / "lift_table.md").write_text(md + "\n")

    blob = {
        "split": split.stats,
        "primary_k": primary_k,
        "baseline": baseline_name,
        "dataset_note": dataset_note,
        "models": {
            b.name: {
                "aggregate": b.aggregate,
                "extras": b.extras,
                "timing": b.timing,
                "ci": {k: list(bootstrap_ci(v, seed=7))
                       for k, v in b.per_playlist.items()
                       if k.startswith(("recall@", "ndcg@"))},
            } for b in bundles
        },
        **(extra or {}),
    }
    write_json(d / "metrics.json", blob)
    np.savez_compressed(
        d / "per_playlist_metrics.npz",
        **{f"{b.name}::{k}": v for b in bundles for k, v in b.per_playlist.items()},
    )
    return {"markdown": d / "lift_table.md", "json": d / "metrics.json"}
