"""Summarize a benchmark trial: python bench/report.py <trial>"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ["mlp", "regression", "cnn", "textcls", "api", "edit", "attn", "ae", "refactor", "pipeline",
         "tabular", "digits", "seqcls", "full", "fusion", "vit", "semi"]


def toks(text: str) -> int:
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception:  # noqa: BLE001
        return -1


def main() -> None:
    trial = sys.argv[1] if len(sys.argv) > 1 else "t1"
    run = ROOT / "runs" / trial
    recs = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    agents = {}
    if (run / "agents.json").exists():
        agents = json.loads((run / "agents.json").read_text(encoding="utf-8"))
    by = defaultdict(list)
    for r in recs:
        by[(r["lang"], r["task"])].append(r)

    print(f"| task | lang | result | attempts | outcomes | final tokens | agent tokens |")
    print(f"|---|---|---|---|---|---|---|")
    totals = defaultdict(Counter)
    tasks = [t for t in TASKS if any(k[1] == t for k in by)]
    for t in tasks:
        for lang in ("py", "kata"):
            rs = sorted(by.get((lang, t), []), key=lambda r: r["n"])
            src = run / lang / t / f"solution.{lang}"
            ft = toks(src.read_text(encoding="utf-8")) if src.exists() else 0
            passed = any(r["outcome"] == "pass" for r in rs)
            outs = " → ".join(r["outcome"] + (f"({','.join(c for c in r.get('codes', []) if c.startswith('E'))})"
                                               if r["outcome"] == "static_error" else "") for r in rs)
            ag = agents.get(f"{lang}/{t}", {})
            print(f"| {t} | {lang} | {'PASS' if passed else 'FAIL'} | {len(rs)} | {outs} | {ft} | {ag.get('tokens', '?')} |")
            c = totals[lang]
            c["tasks"] += 1
            c["solved"] += passed
            c["first_try"] += bool(rs) and rs[0]["outcome"] == "pass"
            c["attempts"] += len(rs)
            c["final_tokens"] += ft
            c["agent_tokens"] += ag.get("tokens", 0)
            c["agent_seconds"] += ag.get("seconds", 0)
            for r in rs:
                c[r["outcome"]] += 1
    print()
    for lang, c in totals.items():
        print(lang, dict(c))
    print()
    ref = {lang: sum(toks((ROOT / "reference" / {"kata": "aileron"}.get(lang, lang) / f"{t}.{ {'kata': 'ail'}.get(lang, lang)}").read_text(encoding="utf-8")) for t in tasks)
           for lang in ("py", "kata")}
    print("reference solution tokens (o200k):", ref)


if __name__ == "__main__":
    main()
