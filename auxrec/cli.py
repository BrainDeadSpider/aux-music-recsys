"""AUX command line.

    python -m auxrec.cli build      [--force]
    python -m auxrec.cli eval       [--fast] [--tune]
    python -m auxrec.cli recommend  "rainy evening indie that builds energy"
    python -m auxrec.cli demo
    python -m auxrec.cli judge      [--calibrate]
    python -m auxrec.cli guardrails
    python -m auxrec.cli cost
    python -m auxrec.cli cv-bullet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import REPO_ROOT, load_config
from .utils import LOG, ensure_dir, read_json, set_seed, write_json

DEMO_QUERIES = [
    "rainy-evening indie that slowly builds energy",
    "high-tempo punjabi hip hop for the gym",
    "instrumental lo-fi for deep work, nothing with vocals",
    "90s acoustic folk, deep cuts only, wind down for sleep",
    "disco funk for a dinner party but skip anything by the obvious names",
]


# --------------------------------------------------------------------------- #
def cmd_build(args) -> int:
    from .data.build import build_dataset
    cfg = load_config(args.config)
    if args.source:
        cfg.data.source = args.source
    ds = build_dataset(cfg, force=args.force)
    print(ds.describe())
    print(f"\nwritten to {cfg.processed}")
    return 0


def cmd_eval(args) -> int:
    from .experiments import run_offline
    cfg = load_config(args.config)
    if args.source:
        cfg.data.source = args.source
    summary = run_offline(cfg, force_rebuild=args.force, fast=args.fast, tune=args.tune)
    print()
    print((cfg.reports / "lift_table.md").read_text())
    print(json.dumps(summary["lift_vs_popularity"], indent=2))
    return 0


def _pipeline(args):
    from .pipeline import ConversationalRecommender
    cfg = load_config(args.config)
    if getattr(args, "source", None):
        cfg.data.source = args.source
    set_seed(cfg.seed)
    return ConversationalRecommender(cfg).build(fit_heavy=not getattr(args, "light", False))


def cmd_recommend(args) -> int:
    rec = _pipeline(args)
    res = rec.recommend(" ".join(args.query), k=args.k)
    print()
    print(res.as_text())
    if args.json:
        print()
        print(json.dumps({"query": res.query,
                          "filters": res.filters.model_dump(),
                          "tracks": [t.__dict__ for t in res.tracks],
                          "latency_ms": res.latency_ms,
                          "cost_usd": res.cost_usd,
                          "notes": res.notes}, indent=2, default=str))
    return 0


def cmd_demo(args) -> int:
    rec = _pipeline(args)
    out = []
    for q in DEMO_QUERIES:
        res = rec.recommend(q, k=args.k)
        print("\n" + "═" * 78)
        print(res.as_text())
        out.append({"query": q, "filters": res.filters.model_dump(),
                    "tracks": [f"{t.name} — {t.artist}" for t in res.tracks],
                    "latency_ms": res.latency_ms, "cost_usd": res.cost_usd})
    d = ensure_dir(rec.cfg.reports)
    write_json(d / "demo_output.json", out)
    print("\n" + "═" * 78)
    print(json.dumps(rec.client.tracker.summary(), indent=2))
    return 0


def cmd_guardrails(args) -> int:
    from .llm.client import LLMClient
    from .llm.guardrails import run_suite
    cfg = load_config(args.config)
    summary = run_suite(LLMClient(cfg.llm), out_dir=cfg.reports)
    print((cfg.reports / "guardrail_report.md").read_text())
    return 0 if summary["fail"] == 0 else 1


def cmd_judge(args) -> int:
    from .llm.client import LLMClient
    from .llm.judge import JudgeGrade, calibration_report, judge_playlist, load_human_grades
    cfg = load_config(args.config)
    prompts_path = REPO_ROOT / "evals" / "prompts_25.jsonl"
    prompts = [json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip()]

    rec = _pipeline(args)
    client: LLMClient = rec.client
    grades: list[JudgeGrade] = []
    generated: list[dict] = []
    for p in prompts[: args.limit or len(prompts)]:
        res = rec.recommend(p["request"], k=p.get("k", 15))
        listing = [f"{t.name} — {t.artist}" + (f" ({t.year})" if t.year else "")
                   for t in res.tracks]
        g = judge_playlist(client, p["id"], p["request"], listing)
        grades.append(g)
        generated.append({"id": p["id"], "request": p["request"], "tracks": listing,
                          "judge_score": g.set_score, "judge_reasons": g.reasons})
        print(f"{p['id']:<10} judge={g.set_score}  {p['request'][:56]}")

    d = ensure_dir(cfg.reports)
    write_json(d / "judge_runs.json", generated)
    # the grading sheet a human actually fills in
    sheet = d / "human_grades_to_fill.csv"
    sheet.write_text("prompt_id,request,human_score\n" + "\n".join(
        f'{g["id"]},"{g["request"]}",' for g in generated) + "\n")

    human = load_human_grades(REPO_ROOT / "evals" / "human_grades.csv")
    blob = calibration_report(grades, human, out_dir=d)
    print()
    print((d / "judge_calibration.md").read_text())
    if not blob.get("calibrated"):
        print(f"→ grading sheet written to {sheet}\n"
              f"  fill the human_score column (1-5), save it to evals/human_grades.csv, "
              f"and re-run this command.")
    print(json.dumps(client.tracker.per_task(), indent=2))
    return 0


def cmd_cost(args) -> int:
    cfg = load_config(args.config)
    trace = Path(cfg.llm.trace_path)
    if not trace.exists():
        print(f"no trace at {trace} — run `recommend`, `demo` or `judge` first")
        return 1
    import numpy as np
    rows = [json.loads(l) for l in trace.read_text().splitlines() if l.strip()]
    print(f"{len(rows)} LLM calls traced at {trace}\n")
    print(f"{'task':<18}{'n':>6}{'tok_in':>10}{'tok_out':>9}"
          f"{'p50 ms':>9}{'p95 ms':>9}{'$ total':>11}{'$ / call':>11}")
    for task in sorted({r["task"] for r in rows}):
        sub = [r for r in rows if r["task"] == task]
        lat = np.array([r["latency_ms"] for r in sub])
        cost = np.array([r["cost_usd"] for r in sub])
        print(f"{task:<18}{len(sub):>6}{sum(r['input_tokens'] for r in sub):>10}"
              f"{sum(r['output_tokens'] for r in sub):>9}"
              f"{np.percentile(lat, 50):>9.0f}{np.percentile(lat, 95):>9.0f}"
              f"{cost.sum():>11.5f}{cost.mean():>11.6f}")
    if all(r.get("stub") for r in rows):
        print("\n⚠️  every call was STUBBED (no ANTHROPIC_API_KEY). "
              "Latency and token counts are not real; do not quote them.")
    return 0


def cmd_cv_bullet(args) -> int:
    """Print the CV bullet with the numbers from the last real run pasted in.

    Generated, not typed. A results table and a CV bullet that disagree is the
    exact failure this repo exists to prevent.
    """
    cfg = load_config(args.config)
    s_path = cfg.reports / "summary.json"
    if not s_path.exists():
        print("run `python -m auxrec.cli eval` first")
        return 1
    s = read_json(s_path)
    real = s["data_source"] == "mpd"
    lift = s["lift_vs_popularity"]
    best = s["best_model"]

    banner = ("" if real else
              "\n⚠️  THESE NUMBERS CAME FROM SYNTHETIC DATA. They are not CV-eligible.\n"
              "    Set data.source: mpd in config.yaml, run `make real`, then re-run this.\n")
    calib = cfg.reports / "judge_calibration.json"
    judge_line = ""
    if calib.exists():
        c = read_json(calib)
        if c.get("calibrated"):
            judge_line = (f"LLM-as-judge evaluation calibrated to {c['n_paired']} "
                          f"human-graded prompts (κ={c['quadratic_weighted_kappa']:.2f}, "
                          f"{100 * c['within_one_agreement']:.0f}% within ±1); ")

    print(banner)
    print("── SAFE CORE (CV-1 / CV-3) " + "─" * 46)
    print(
        f"AUX — Music Recommendation Engine (Spotify Million Playlist Dataset)\n"
        f"· Built a two-stage recommender over "
        f"{s['n_train_playlists'] + s['n_test_playlists']:,} playlists / {s['n_tracks']:,} tracks "
        f"({s['n_train_interactions']:,} interactions): item-item co-occurrence CF and ALS "
        f"embedding candidate generation with a leave-last-N offline evaluation harness "
        f"(Recall@50, NDCG@50, R-precision) — {best['name']} reached "
        f"Recall@50 {best['value']:.3f} vs {s['baseline']['value']:.3f} for a popularity "
        f"baseline, a {lift['rel_lift'] * 100:.0f}% lift "
        f"(paired-bootstrap 95% CI {lift['ci_low'] * 100:+.2f} to {lift['ci_high'] * 100:+.2f} pts)"
    )
    print("\n── CONTRACT ADDS (CV-2 / CV-4, only once every clause is true) " + "─" * 10)
    print(
        f"· Natural-language playlist interface — LLM intent parsing into a typed filter "
        f"schema over hybrid (BM25 + ALS embedding) retrieval; {judge_line}"
        f"prompt-injection guardrail suite; per-query cost and p95 latency instrumentation"
    )
    print("\n(Every number above is read from results/summary.json — regenerate, never retype.)")
    return 0


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    # Windows consoles default to cp1252 and mangle the UTF-8 in our reports
    # into mojibake. The files on disk were always fine; only the terminal
    # rendering was broken.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    p = argparse.ArgumentParser("auxrec", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build"); b.add_argument("--force", action="store_true")
    b.add_argument("--source", choices=["synthetic", "mpd"]); b.set_defaults(fn=cmd_build)

    e = sub.add_parser("eval")
    e.add_argument("--force", action="store_true"); e.add_argument("--fast", action="store_true")
    e.add_argument("--tune", action="store_true")
    e.add_argument("--source", choices=["synthetic", "mpd"]); e.set_defaults(fn=cmd_eval)

    r = sub.add_parser("recommend"); r.add_argument("query", nargs="+")
    r.add_argument("-k", type=int, default=20); r.add_argument("--json", action="store_true")
    r.add_argument("--light", action="store_true"); r.set_defaults(fn=cmd_recommend)

    d = sub.add_parser("demo"); d.add_argument("-k", type=int, default=12)
    d.add_argument("--light", action="store_true"); d.set_defaults(fn=cmd_demo)

    g = sub.add_parser("guardrails"); g.set_defaults(fn=cmd_guardrails)

    j = sub.add_parser("judge"); j.add_argument("--limit", type=int, default=0)
    j.add_argument("--calibrate", action="store_true")
    j.add_argument("--light", action="store_true"); j.set_defaults(fn=cmd_judge)

    c = sub.add_parser("cost"); c.set_defaults(fn=cmd_cost)
    v = sub.add_parser("cv-bullet"); v.set_defaults(fn=cmd_cv_bullet)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
