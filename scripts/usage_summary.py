#!/usr/bin/env python3
"""Summarise the served notebooks' usage logs (standard library only).

    python3 scripts/usage_summary.py usage-logs/            # every day
    python3 scripts/usage_summary.py usage-logs/ --days 14  # the last 14 days

Reads the ``usage-*.jsonl`` files written by :mod:`aif_traffic.usage_log` and
prints, per day (UTC): sessions per notebook, runs started / finished / failed /
abandoned with their median run time, and countries; then the totals. A run
counts as abandoned when it has no "done" or "fail" line (the visitor closed
the tab or the server restarted mid-run). Bot sessions are counted separately.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path


def load(paths: list[Path]) -> list[dict]:
    records = []
    for d in paths:
        files = sorted(d.glob("usage-*.jsonl")) if d.is_dir() else [d]
        for f in files:
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    records.sort(key=lambda r: r.get("time", ""))
    return records


def summarise(records: list[dict]) -> dict:
    """Per-day counters; also returns the run outcomes keyed by session+action."""
    days: dict[str, dict] = defaultdict(lambda: {
        "sessions": Counter(), "bots": 0, "countries": Counter(),
        "runs": Counter(), "outcome": Counter(), "seconds": []})
    bots: set[str] = set()
    open_runs: dict[tuple, str] = {}
    for r in records:
        day = r.get("time", "")[:10]
        key = (r.get("notebook"), r.get("session"))
        ev = r.get("event")
        d = days[day]
        if ev == "open":
            if r.get("browser") == "bot":
                bots.add(key)
                d["bots"] += 1
                continue
            d["sessions"][r.get("notebook")] += 1
            if r.get("country"):
                d["countries"][r["country"]] += 1
        elif key in bots:
            continue
        elif ev == "run":
            d["runs"][f'{r.get("notebook")}:{r.get("action")}'] += 1
            open_runs[key + (r.get("action"),)] = day
        elif ev in ("done", "fail"):
            start_day = open_runs.pop(key + (r.get("action"),), day)
            days[start_day]["outcome"][ev] += 1
            if ev == "done" and isinstance(r.get("seconds"), (int, float)):
                days[start_day]["seconds"].append(r["seconds"])
    for (_, _, _), day in open_runs.items():
        days[day]["outcome"]["abandoned"] += 1
    return dict(sorted(days.items()))


def fmt_counter(c: Counter) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.most_common()) or "-"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", type=Path, default=[Path("usage-logs")],
                    help="usage-logs directory or .jsonl files (default: usage-logs/)")
    ap.add_argument("--days", type=int, default=None,
                    help="only the last N days")
    args = ap.parse_args()
    records = load(args.paths)
    if not records:
        print("no usage records found in", ", ".join(map(str, args.paths)))
        return 1
    days = summarise(records)
    if args.days:
        since = (date.today() - timedelta(days=args.days - 1)).isoformat()
        days = {k: v for k, v in days.items() if k >= since}

    tot_sessions, tot_runs, tot_out, tot_countries = Counter(), Counter(), Counter(), Counter()
    tot_secs, tot_bots = [], 0
    for day, d in days.items():
        n_s, n_r = sum(d["sessions"].values()), sum(d["runs"].values())
        if not (n_s or n_r or d["bots"]):
            continue
        med = f'{statistics.median(d["seconds"]):.0f}s' if d["seconds"] else "-"
        print(f"{day}  sessions {n_s:3d}  runs {n_r:3d}  "
              f"(done {d['outcome']['done']}, failed {d['outcome']['fail']}, "
              f"abandoned {d['outcome']['abandoned']}; median {med})"
              + (f"  bots {d['bots']}" if d["bots"] else ""))
        print(f"            notebooks: {fmt_counter(d['sessions'])}")
        if n_r:
            print(f"            runs:      {fmt_counter(d['runs'])}")
        if d["countries"]:
            print(f"            countries: {fmt_counter(d['countries'])}")
        tot_sessions.update(d["sessions"]); tot_runs.update(d["runs"])
        tot_out.update(d["outcome"]); tot_countries.update(d["countries"])
        tot_secs += d["seconds"]; tot_bots += d["bots"]

    print()
    med = f"{statistics.median(tot_secs):.0f}s" if tot_secs else "-"
    print(f"total  sessions {sum(tot_sessions.values())}  runs {sum(tot_runs.values())}  "
          f"(done {tot_out['done']}, failed {tot_out['fail']}, "
          f"abandoned {tot_out['abandoned']}; median {med})  bots {tot_bots}")
    print(f"       notebooks: {fmt_counter(tot_sessions)}")
    print(f"       runs:      {fmt_counter(tot_runs)}")
    print(f"       countries: {fmt_counter(tot_countries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
