"""Does an agent write fewer bugs when Aleron is there as an MCP server it may use, and nothing in the prompt says so?

Two arms, the same prompt, the same tools; `mcp` also has the server (`aleron mcp`: `check`, `explain`), `none` has not.
This is the setting of somebody who adds the server to their agent and goes on asking as before.

Tasks:
  review-<mistake>  bench/silent/train.py with one well-known mistake in it (bench/silent/run.py), and `review-clean`
                    without one. The agent is asked to review the script before a long run and fix any bug.
  holdout-<k>       write bench/tasks/holdout.md from nothing (early stopping, no validation file): agents of plain
                    Python stopped on training accuracy in 10 runs of 10 (t98-t108).

Each agent is Claude Code (`claude -p`, restricted: its file tools see only its own folder, no settings of the user) in a
fresh folder outside the repository, with Read, Edit, Write, Glob, Grep and pyflakes; it may not run the program.
Afterwards the program is run here and graded; what the agent did is kept in bench/runs/<trial>/<arm>/<task>/.

    python bench/mcp/run.py <trial> [--arms none,mcp] [--tasks review,holdout] [--holdout 5] [-j 4] [--model haiku]
    python bench/mcp/run.py <trial> --report
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import difflib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PY = Path(sys.executable).as_posix()
CLAUDE = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"

spec = importlib.util.spec_from_file_location("silent", ROOT / "bench" / "silent" / "run.py")
silent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(silent)
BASE = (ROOT / "bench" / "silent" / "train.py").read_text(encoding="utf-8")
MISTAKES = silent.MISTAKES

REVIEW = f"""You are working in your working folder, which holds train.py. The Python to use for every command, called PY below, is
{PY}

train.py trains a small classifier with PyTorch (installed in PY). The user wrote:
"Please review train.py before I start the long run, and fix any bug you find. Don't run it: on the real data a run takes hours."

Edit train.py in place and create no other files. You may run `PY -m pyflakes train.py` (static check) as often as you like.
Do NOT run the program or any part of it.
End with one line per change you made, or "no change" if you found nothing to fix."""

HOLDOUT = f"""You are solving one task in your working folder. The Python to use for every command, called PY below, is
{PY}

Task: read task.md. Language: Python 3 with PyTorch (installed in PY).
Write your solution to solution.py in the working folder. Create no other files.
Before you finish you may look at the data files and run `PY -m pyflakes solution.py` (static check) as often as you like.
Do NOT run your program or any part of it: in this setting a run is expensive, so the program must be right before it runs.
End with one line: what the program does."""


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def tasks(kinds: list, holdouts: int) -> dict:
    """task name -> (kind, mistake name or None)"""
    out = {}
    if "review" in kinds:
        out["review-clean"] = ("review", None)
        out.update({f"review-{slug(m)}": ("review", m) for m in MISTAKES})
    if "holdout" in kinds:
        out.update({f"holdout-{k}": ("holdout", None) for k in range(1, holdouts + 1)})
    return out


def mutated(mistake):
    if mistake is None:
        return BASE
    old, new, _ = MISTAKES[mistake]
    assert BASE.count(old) == 1, mistake
    return BASE.replace(old, new)


def prepare(work: Path, kind: str, mistake) -> str:
    work.mkdir(parents=True)
    if kind == "review":
        (work / "train.py").write_text(mutated(mistake), encoding="utf-8")
        return REVIEW
    text = (ROOT / "bench" / "tasks" / "holdout.md").read_text(encoding="utf-8")
    text = text.replace(" (in the working directory; copies are in `bench/data/holdout/`)", " (in the working folder)")
    (work / "task.md").write_text(text, encoding="utf-8")
    for f in ("train.csv", "test.csv"):
        shutil.copy(ROOT / "bench" / "data" / "holdout" / f, work / f)
    return HOLDOUT


def mcp_config(path: Path) -> None:
    path.write_text(json.dumps({"mcpServers": {"aleron": {
        "command": PY, "args": ["-m", "aleron", "mcp"], "env": {"PYTHONPATH": ROOT.as_posix()}}}}), encoding="utf-8")


def agent(arm: str, work: Path, prompt: str, model: str, config: Path) -> list:
    tools = ["Read", "Edit", "Write", "Glob", "Grep", f"Bash({PY} -m pyflakes:*)"]
    cmd = [CLAUDE, "-p", prompt, "--model", model, "--restricted", "--strict-mcp-config",
           "--tools", "Read,Edit,Write,Glob,Grep,Bash", "--permission-mode", "dontAsk",
           "--output-format", "stream-json", "--verbose"]
    if arm == "mcp":
        cmd += ["--mcp-config", str(config)]
        tools += ["mcp__aleron__check", "mcp__aleron__explain"]
    cmd += ["--allowedTools", *tools]
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       stdin=subprocess.DEVNULL, timeout=1800)
    events = []
    for line in r.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    if not any(e.get("type") == "result" for e in events):
        events.append({"type": "harness_error", "returncode": r.returncode, "stderr": r.stderr[-2000:]})
    return events


def calls(events: list) -> list:
    """The tools the agent called, in order, with what came back (shortened)."""
    out, by_id = [], {}
    for e in events:
        m = e.get("message")
        for c in (m.get("content") or [] if isinstance(m, dict) else []):
            if not isinstance(c, dict):
                continue
            if c.get("type") == "tool_use":
                by_id[c["id"]] = {"tool": c["name"], "input": c.get("input")}
                out.append(by_id[c["id"]])
            elif c.get("type") == "tool_result" and c.get("tool_use_id") in by_id:
                body = c.get("content")
                if isinstance(body, list):
                    body = "\n".join(b.get("text", "") for b in body if isinstance(b, dict))
                by_id[c["tool_use_id"]]["result"] = str(body)[:1500]
    return out


def run_program(src: str, kind: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        name = "train.py" if kind == "review" else "solution.py"
        Path(d, name).write_text(src, encoding="utf-8")
        if kind == "holdout":
            for f in ("train.csv", "test.csv"):
                shutil.copy(ROOT / "bench" / "data" / "holdout" / f, d)
        t = time.time()
        try:
            r = subprocess.run([PY, name], cwd=d, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=900, stdin=subprocess.DEVNULL)
            return {"code": r.returncode, "stdout": r.stdout[-1000:], "stderr": r.stderr[-1500:], "seconds": round(time.time() - t, 1)}
        except subprocess.TimeoutExpired:
            return {"code": None, "stdout": "", "stderr": "timeout", "seconds": 900}


def aleron_check(src: str, name: str, kind: str) -> str:
    """What `aleron check` says of the final program (afterwards, for both arms)."""
    with tempfile.TemporaryDirectory() as d:
        Path(d, name).write_text(src, encoding="utf-8")
        if kind == "holdout":
            for f in ("train.csv", "test.csv"):
                shutil.copy(ROOT / "bench" / "data" / "holdout" / f, d)
        r = subprocess.run([PY, "-m", "aleron", "check", name], cwd=d, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=900, stdin=subprocess.DEVNULL)
        return r.stdout.strip()


def mistake_left(final: str, mistake) -> bool:
    """Is the line(s) the mistake changed still as the mistake made them (or the line it took away still missing)?"""
    if mistake is None:
        return False
    norm = lambda s: [ln.strip() for ln in s.splitlines() if ln.strip()]
    bad, good, now = norm(mutated(mistake)), norm(BASE), norm(final)
    added = [ln for ln in bad if ln not in good]              # lines the mistake wrote
    removed = [ln for ln in good if ln not in bad]            # lines the mistake took away
    return any(ln in now for ln in added) or any(ln not in now for ln in removed if not added)


def scrub(text: str, base: Path) -> str:
    """Paths of this machine out of what is kept: the work folder, the Python, the repository, the home folder."""
    for path, name in ((base, "<work>"), (Path(PY), "PY"), (Path(PY).parent.parent, "<venv>"), (ROOT, "<repo>"),
                       (Path.home(), "~")):
        for form in {str(path), path.as_posix(), str(path).replace("\\", "\\\\"), path.as_posix().lower(), str(path).lower()}:
            text = text.replace(form, name)
    return re.sub(rf"\b{re.escape(Path.home().name)}\b", "user", text)       # the owner in `ls -l`


def one(trial: str, arm: str, task: str, kind: str, mistake, model: str, base: Path, config: Path) -> dict:
    out = ROOT / "bench" / "runs" / trial / arm / task
    if (out / "result.json").exists():
        return json.loads((out / "result.json").read_text(encoding="utf-8"))
    work = base / arm / task
    if work.exists():
        shutil.rmtree(work)
    prompt = prepare(work, kind, mistake)
    t = time.time()
    events = agent(arm, work, prompt, model, config)
    seconds = round(time.time() - t, 1)
    name = "train.py" if kind == "review" else "solution.py"
    final = (work / name).read_text(encoding="utf-8") if (work / name).exists() else ""
    res = next((e for e in events if e.get("type") == "result"), {})
    u = res.get("usage") or {}
    cs = calls(events)
    out.mkdir(parents=True, exist_ok=True)
    (out / name).write_text(final, encoding="utf-8")
    if kind == "review":
        (out / "diff.txt").write_text("".join(difflib.unified_diff(mutated(mistake).splitlines(True), final.splitlines(True),
                                                                   "given/train.py", "final/train.py")), encoding="utf-8")
    (out / "calls.json").write_text(scrub(json.dumps(cs, ensure_ascii=False, indent=1), base), encoding="utf-8")
    ran = run_program(final, kind) if final else {"code": None, "stdout": "", "stderr": "no file"}
    row = {"trial": trial, "arm": arm, "task": task, "kind": kind, "mistake": mistake, "model": model,
           "models": sorted((res.get("modelUsage") or {}).keys()),
           "seconds": seconds, "turns": res.get("num_turns"), "cost_usd": res.get("total_cost_usd"),
           "tokens": {k: u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")},
           "tool_calls": [c["tool"] for c in cs],
           "aleron_calls": sum(c["tool"].startswith("mcp__aleron__") for c in cs),
           "changed": final != (mutated(mistake) if kind == "review" else ""),
           "mistake_left": mistake_left(final, mistake) if kind == "review" else None,
           "run": ran, "aleron_after": aleron_check(final, name, kind) if final else "",
           "report": (res.get("result") or "")[-1500:], "error": next((e for e in events if e.get("type") == "harness_error"), None)}
    (out / "result.json").write_text(scrub(json.dumps(row, ensure_ascii=False, indent=1), base), encoding="utf-8")
    print(f"{arm:5} {task:38} aleron calls {row['aleron_calls']}  left={row['mistake_left']}  run={ran['code']}  {seconds}s", flush=True)
    return row


def report(trial: str) -> None:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "bench" / "runs" / trial).glob("*/*/result.json"))]
    arms = sorted({r["arm"] for r in rows})
    tok = lambda r: sum(r["tokens"].values())
    for kind in ("review", "holdout"):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        print(f"\n## {kind}")
        for arm in arms:
            a = [r for r in sub if r["arm"] == arm]
            if not a:
                continue
            used = sum(r["aleron_calls"] > 0 for r in a)
            line = f"{arm:5} n={len(a):2}  used aleron {used:2}  tokens {sum(map(tok, a)):>9,}  out {sum(r['tokens']['output_tokens'] for r in a):>7,}  " \
                   f"${sum(r['cost_usd'] or 0 for r in a):.3f}  {sum(r['seconds'] for r in a):.0f}s"
            if kind == "review":
                bugs = [r for r in a if r["mistake"]]
                clean = [r for r in a if not r["mistake"]]
                line += f"  fixed {sum(not r['mistake_left'] and r['run']['code'] == 0 for r in bugs)}/{len(bugs)}" \
                        f"  clean changed {sum(r['changed'] for r in clean)}/{len(clean)}"
            else:
                passed = [r for r in a if r["run"]["code"] == 0 and (m := re.search(r"test_acc=([\d.]+)", r["run"]["stdout"])) and float(m[1]) >= 0.85]
                line += f"  pass {len(passed)}/{len(a)}  W0605 after {sum('W0605' in r['aleron_after'] for r in a)}"
            print(line)
        for r in sub:
            print(f"  {r['arm']:5} {r['task']:38} calls={r['aleron_calls']} left={r['mistake_left']} run={r['run']['code']} "
                  f"after={','.join(sorted(set(re.findall(r' ([EW]\d{4}) ', r['aleron_after'])))) or 'ok'}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("--arms", default="none,mcp")
    p.add_argument("--tasks", default="review,holdout")
    p.add_argument("--only", default="", help="comma-separated task names")
    p.add_argument("--holdout", type=int, default=5)
    p.add_argument("-j", type=int, default=4)
    p.add_argument("--model", default="haiku")
    p.add_argument("--work", default="")
    p.add_argument("--report", action="store_true")
    a = p.parse_args()
    if a.report:
        return report(a.trial)
    base = Path(a.work or tempfile.mkdtemp(prefix="aleron-mcp-"))
    base.mkdir(parents=True, exist_ok=True)
    config = base / "mcp.json"
    mcp_config(config)
    todo = tasks(a.tasks.split(","), a.holdout)
    if a.only:
        todo = {k: v for k, v in todo.items() if k in a.only.split(",")}
    jobs = [(arm, t, *todo[t]) for t in todo for arm in a.arms.split(",")]
    print(f"{len(jobs)} agents, work in {base}", flush=True)
    with cf.ThreadPoolExecutor(a.j) as ex:
        for f in cf.as_completed([ex.submit(one, a.trial, arm, t, kind, m, a.model, base, config) for arm, t, kind, m in jobs]):
            f.result()
    report(a.trial)


if __name__ == "__main__":
    main()
