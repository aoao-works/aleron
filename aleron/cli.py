"""aleron command line: check | sig | build | run | explain | builtins."""
from __future__ import annotations

import json
import os
import re
import sys

from . import __version__
from .builtins import BUILTINS, LAYERS
from .checker import fmt_effects
from .compiler import Result, analyze, build, learning
from .diagnostics import CODES, shown, waived
from .types import LayerT, ModelT


def _read(path: str) -> str:
    from . import launch
    if path in launch.TEXTS:
        return launch.TEXTS[path]
    with open(path, encoding="utf-8") as f:
        return f.read().removeprefix("\ufeff")


def _report(r: Result, file: str, as_json: bool, untranslated=None) -> None:
    if as_json:
        out = {"ok": r.ok, "diagnostics": [d.to_json(file) for d in r.diags]}
        if untranslated:
            out["untranslated"] = {"line": untranslated[0], "msg": untranslated[1], "note": untranslated_note(untranslated)}
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    if r.diags:
        print(shown(r.diags, file))
    if untranslated:                # an `ok` with less checked than usual says so
        print(f"note: {untranslated_note(untranslated)}")
    if not r.diags:
        print("ok")


def untranslated_note(u) -> str:
    where = f"line {u[0]} cannot be translated to Aleron yet ({u[1]})" if u[0] else f"it cannot be translated to Aleron yet ({u[1]})"
    return (where + ", so the checks that follow data through the program did not run on this file (W06xx: test or "
            "validation rows used in training or selection, early stopping on training rows); the other checks did")


def check_python(file: str, torch=True) -> Result:
    """A .py file is Python, whatever else Aleron could read it as."""
    from . import plain
    src = _read(file)
    found = plain.check(src, file, imports_all=True, torch=torch)
    if found is None:
        return analyze(src, file)
    r = learning(src, Result(None, None, found))
    r.diags = waived(r.diags, src)
    return r


def cmd_check(a) -> int:
    """`aleron check FILE...`: files and folders; --json (one list for all), --github (annotations of GitHub Actions)."""
    from .launch import files_in
    paths = a.file if isinstance(a.file, list) else [a.file]
    files = [f for p in paths for f in (files_in(p) if os.path.isdir(p) else [p])]
    github = getattr(a, "github", False)
    if len(files) == 1 and not github:
        return check_one(a, files[0])
    from types import SimpleNamespace
    import contextlib
    import io
    every, bad, notes = [], 0, []
    for f in files:
        with contextlib.redirect_stdout(io.StringIO()):
            r = check_one(SimpleNamespace(file=f, json=True, types=False), f)
        bad |= r
        every += _last[0]
        if _last[1]:
            notes.append({"file": f, "line": _last[1][0], "msg": _last[1][1], "note": untranslated_note(_last[1])})
    if a.json:
        print(json.dumps({"ok": not bad, "diagnostics": every, **({"untranslated": notes} if notes else {})},
                         ensure_ascii=False, indent=1))
    elif github:
        for d in every:
            text = d["msg"] + (f" (fix: {d['fix']})" if d.get("fix") else "")
            text = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::{d['severity']} file={d['file'].replace(os.sep, '/')},line={d['line']},col={d['col']},title=Aleron {d['code']}::{text}")
        for n in notes:
            print(f"::notice file={n['file'].replace(os.sep, '/')},line={n['line'] or 1},title=Aleron: not all checked::{n['note']}")
        print(f"{len(files)} file(s) checked, {sum(d['severity'] == 'error' for d in every)} error(s), "
              f"{sum(d['severity'] == 'warning' for d in every)} warning(s)")
    else:
        for d in every:
            print(f"{d['file']}:{d['line']} {d['code']} {d['msg']}" + (f"; fix: {d['fix']}" if d.get("fix") else ""))
        for n in notes:
            print(f"{n['file']}: note: {n['note']}")
        if not every:
            print("ok")
    return bad


_last: list = [[], None]      # the diagnostics of the last file check_one looked at, as in --json; and where it was not translated


def check_one(a, file) -> int:
    a.file = file
    from . import diagnostics
    diagnostics.WAIVED.clear()
    from . import plain
    plain.UNTRANSLATED.clear()
    r = analyze(_read(a.file), a.file) if not a.file.endswith(".py") else check_python(a.file)
    untranslated = plain.UNTRANSLATED[0] if plain.UNTRANSLATED else None
    _last[0], _last[1] = [d.to_json(a.file) for d in r.diags], untranslated
    _report(r, a.file, a.json, untranslated)
    if not a.json and diagnostics.WAIVED:
        print(diagnostics.told_waived())
    if not a.json:
        _log_check(a.file, _read(a.file), [{"code": d.code, "line": d.line, "msg": d.msg} for d in r.diags])
    if r.ok and not a.json and r.checker is not None and "main" in r.checker.fns:
        from .guard import may_reach
        hosts = sorted(e[4:] for e in r.checker.fns["main"].effects if e.startswith("net:"))
        if hosts and not all(map(may_reach, hosts)):
            print("note: the person running it must allow " + ", ".join(hosts))
    if getattr(a, "types", False) and r.checker is not None and not a.json:
        _print_types(r)
    if r.ok:
        from .launch import keep
        keep(a.file, r)
    return 0 if r.ok else 1


# fixes written in Python for diagnostics whose Aleron fix shows Aleron code
PY_FIXES = {
    "W0605": "decide on rows the model never trains on: p = np.random.default_rng(0).permutation(len(d)); "
             "tr, va = d[p[:k]], d[p[k:]]; train on tr, early-stop / select on va",
    "W0606": "keep the selected weights: best_state = copy.deepcopy(model.state_dict()) when the metric improves, "
             "and model.load_state_dict(best_state) before the test score",
    "E0605": "compute the loss with the model whose parameters the optimizer holds: "
             "opt = torch.optim.Adam(model.parameters()), loss = F.cross_entropy(model(xb), yb)",
    "E0604": "index inputs and targets with the same rows: idx = perm[i:i + B]; model(x[idx]), y[idx]",
    "E0307": "pass the raw scores: F.cross_entropy applies log_softmax itself",
}


def _log_check(path: str, src: str, diags: list) -> None:
    """Opt-in record of every check (for studying what writers run into): append to the first
    `.aleron-checklog` file found in the folders above the checked file."""
    import time
    from .launch import study
    if marker := study(path):
        with open(marker, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "file": os.path.abspath(path), "diags": diags,
                                "source": src}, ensure_ascii=False) + "\n")


def cmd_from_python(a) -> int:
    """Translate a PyTorch script to Aleron, check it, and report at the lines of the .py file."""
    import copy
    from .frompy import Unsupported, translate_files
    from .pysafe import safety_tree
    src = _read(a.file)
    from . import diagnostics
    diagnostics.WAIVED.clear()
    from .guard import allow_list
    allow = tuple(allow_list("net", list(getattr(a, "allow_net", None) or ())))
    unsafe = [d for p, d in safety_tree([a.file], allow)]
    if unsafe:                  # nothing of the program runs, not even the probe that learns its data's shapes
        _log_check(a.file, src, [{"code": d.code, "line": d.line, "msg": d.msg} for d in unsafe])
        if a.json:
            print(json.dumps({"ok": False, "diagnostics": [d.to_json(a.file) for d in unsafe]},
                             ensure_ascii=False, indent=1))
            return 1
        print(shown(unsafe, a.file))
        return 1
    try:
        text, lmap, notes, names, extra = translate_files(src, a.file, allow)
    except Unsupported as u:
        _log_check(a.file, src, [{"code": "X0001", "line": u.line, "msg": u.msg}])
        if getattr(a, "fallback", True):
            return _as_python(a, u)
        print(f"{os.path.basename(a.file)}:{u.line} X0001 cannot translate: {u.msg}" + (f"; fix: {u.fix}" if u.fix else ""))
        return 1
    out = a.output or os.path.splitext(a.file)[0] + ".ale"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    for name, body in extra.items():        # the Python an `extern` of the translation calls
        with open(os.path.join(os.path.dirname(os.path.abspath(out)), name), "w", encoding="utf-8") as f:
            f.write(body)
    r = analyze(text, out)
    # Python's PyTorch mixes dtypes in elementwise operations (long == float, long * 0.5): the strict style of the translation
    # does not, but the program is Python
    r.diags = [d for d in r.diags if not (d.code == "E0303" and (
        re.match(r"dtype mismatch: \w+ (==|!=|<=|>=|<|>|\+|-|\*|/) \w+$", d.msg) or d.msg.startswith(("Float scalar with a", "`accuracy` needs integer"))))]
    klines = text.splitlines()

    def py_line(n: int) -> int:
        return lmap[n - 1] if 0 < n <= len(lmap) else n

    def py_names(span: str) -> str:
        return re.sub(r"\b(_?)([A-Za-z]\w*)\b", lambda w: w.group(1) + names.get(w.group(2), w.group(2)), span)

    def remap(s):
        if not s:
            return s
        s = re.sub(r"\bline (\d+)", lambda m: f"line {py_line(int(m.group(1)))}", s)
        # names the translation made up (x2 for a second `x = ...`, model_ for a Aleron keyword) read as in the .py
        return re.sub(r"`([^`]*)`", lambda m: "`" + py_names(m.group(1)) + "`", s)
    pylines = src.splitlines()

    def to_py(d):
        line = py_line(d.line)
        msg, fix = remap(d.msg), remap(d.fix)
        if d.code == "W0108" and 0 < line <= len(pylines) and "load_state_dict" in pylines[line - 1]:
            msg = "the weights loaded here are never used"
            fix = "evaluate (or save) the model after loading the best weights, or drop the load"
        fix = PY_FIXES.get(d.code, fix)
        d = copy.copy(d)
        d.line, d.msg, d.fix = line, msg, fix
        return d
    def placeholder(d) -> bool:
        """W0108 on `best_test = None`: a Python start value the program overwrites before reading (the
        translation had to give it a value; Python's own start is not a mistake)."""
        line = py_line(d.line)
        return d.code == "W0108" and 0 < line <= len(pylines) and re.match(
            r"\s*\w+(\s*,\s*\w+)*\s*=\s*None(\s*,\s*None)*\s*(#.*)?$", pylines[line - 1]) is not None
    r.diags = [d for d in r.diags if not placeholder(d)]
    at_py = [to_py(d) for d in r.diags]
    kept = {id(c) for c in waived(at_py, src)}
    r.diags = [d for d, c in zip(r.diags, at_py) if id(c) in kept]
    from .pycheck import mode_checks
    own = waived(mode_checks(src), src)       # the Python program's own train/eval modes (already at .py lines)
    if a.json:
        diags = [to_py(d) for d in r.diags] + own
        print(json.dumps({"ok": r.ok, "aleron": out, "diagnostics": [d.to_json(a.file) for d in diags]},
                         ensure_ascii=False, indent=1))
        return 0 if r.ok else 1
    _log_check(a.file, src, [{"code": d.code, "line": to_py(d).line, "msg": to_py(d).msg} for d in r.diags]
               + [{"code": d.code, "line": d.line, "msg": d.msg} for d in own])
    for d in r.diags:
        k = klines[d.line - 1].strip() if 0 < d.line <= len(klines) else ""
        d2 = to_py(d)
        print(d2.to_text(a.file) + (f"; as aleron: {k}" if k else ""))
    for d in own:
        print(d.to_text(a.file))
    errors = sum(d.severity == "error" for d in r.diags)
    warnings = len(r.diags) + len(own) - errors
    if errors or warnings:
        if not errors and any(d.code.startswith("W06") and d.code != "W0610" for d in r.diags + own):
            print("not ok: with a W06xx the result cannot be trusted")
        elif not errors:
            print("not ok yet: fix each warning, unless intended")
    else:
        print(f"ok (wrote {out})")
    from .diagnostics import told_waived
    if told_waived():
        print(told_waived())
    return 0 if r.ok else 1


def _as_python(a, u) -> int:
    """A program that cannot be translated yet gets the checks of `aleron check`: they follow its shapes through PyTorch itself."""
    r = check_python(a.file, torch=False)
    note = f"line {str(u.line).split(':')[0]} cannot be translated to Aleron yet ({u.msg}): checked as Python instead"
    if a.json:
        print(json.dumps({"ok": r.ok, "diagnostics": [d.to_json(a.file) for d in r.diags],
                          "untranslated": {"line": u.line, "msg": u.msg}}, ensure_ascii=False, indent=1))
        return 0 if r.ok else 1
    if r.diags:
        print(shown(r.diags, a.file))
    print(f"note: {note}")
    from .diagnostics import told_waived
    if told_waived():
        print(told_waived())
    if r.ok and not r.diags:
        print("ok")
    return 0 if r.ok else 1


def _print_types(r: Result) -> None:
    """Every local's inferred type, per function: ask the checker instead of tracing shapes by hand."""
    from .diagnostics import split_line
    by_fn: dict = {}     # fn -> (line, name) -> distinct types (a fn with untyped parameters: one per call)
    for fn, line, name, ty in r.checker.bindings:
        tys = by_fn.setdefault(fn, {}).setdefault((line, name), [])
        if str(ty) not in tys:
            tys.append(str(ty))
    for fn, rows in by_fn.items():
        sig = r.checker.fns[fn]
        if sig.untyped:
            rets = list(dict.fromkeys(str(t) for t in sig.instances.values())) or ["?"]
            head = f"fn {fn} -> {' | '.join(rets)}"
        else:
            head = f"fn {fn} -> {sig.ret}"
        print(head + (f" uses {fmt_effects(sig.effects)}" if sig.effects else ""))
        for (line, name), tys in sorted(rows.items(), key=lambda kv: kv[0][0]):
            used, ln = split_line(line)
            print(f"  {used + ':' if used else ''}{ln}  {name}: {' | '.join(tys)}")


def _signatures(r: Result) -> dict:
    chk = r.checker
    models = []
    for name in chk.model_defs:
        fields = []
        for fname, t in chk.model_fields[name].items():
            if isinstance(t, LayerT):
                from .builtins import layer_params
                known = all(isinstance(a, (int, float)) for a in t.args)
                fields.append({"name": fname, "layer": str(t),
                               "params": layer_params(t.kind, t.args, dict(t.kw)) if known else None})
            elif isinstance(t, ModelT):
                fields.append({"name": fname, "layer": t.name, "params": chk.model_params(t.name)})
        models.append({"name": name, "args": chk.model_args.get(name, []), "params": chk.model_params(name),
                       "fields": fields})
    fns = []
    for name, s in chk.fns.items():
        if "#" in name:           # a copy of a fn with untyped parameters, for other argument types
            continue
        text = f"fn {name}(" + ", ".join(n if n in s.untyped else f"{n}: {t}" for n, t in s.params) + ")"
        rets = list(dict.fromkeys(str(t) for t in s.instances.values())) if s.untyped else [str(s.ret)]
        if rets and rets != ["Unit"] and rets != ["?"]:
            text += f" -> {' | '.join(rets)}"
        if s.effects:
            text += f" uses {fmt_effects(s.effects)}"
        from .diagnostics import split_line
        used, line = split_line(s.node.line)
        ext = {"extern": s.node.extern} if getattr(s.node, "extern", None) is not None else {}
        if ext:
            text = "extern " + text
        fns.append({"name": name, "sig": text, "line": line, **({"file": used} if used else {}), **ext})
    apis = []
    for name, api in chk.apis.items():
        for m, (ps, ret, path, _) in api.methods.items():
            text = f"{name}.{m}(" + ", ".join(f"{n}: {t}" for n, t in ps) + f") -> {ret}"
            apis.append({"name": f"{name}.{m}", "sig": text, "url": api.base + path,
                         "effect": f'net("{api.host}")'})
    consts = [{"name": n, "type": str(t), "value": v} for n, (t, v, _) in chk.consts.items()]
    return {"consts": consts, "models": models, "fns": fns, "apis": apis}


def cmd_sig(a) -> int:
    r = analyze(_read(a.file), a.file)
    if r.checker is None:
        _report(r, a.file, a.json)
        return 1
    s = _signatures(r)
    if a.json:
        print(json.dumps(s, ensure_ascii=False, indent=1))
    else:
        for c in s["consts"]:
            print(f"const {c['name']} = {json.dumps(c['value'])}")
        for m in s["models"]:
            head = f"model {m['name']}" + (f"({', '.join(a + ': Int' for a in m['args'])})" if m["args"] else "")
            if m["params"] is None:
                print(f"{head}  // params depend on {', '.join(m['args'])}")
            else:
                mib = m["params"] * 4 / 2 ** 20
                print(f"{head}  // {m['params']:,} params, {mib:.2f} MiB f32 (x3 with Adam state)")
            for f in m["fields"]:
                print(f"  {f['name']}: {f['layer']}" + (f"  // {f['params']:,}" if f["params"] is not None else ""))
        for x in s["apis"]:
            print(f"api {x['sig']}  // GET {x['url']}, {x['effect']}")
        for f in s["fns"]:
            print(f["sig"] + (f"  // Python: {f['extern']} (not checked inside)" if "extern" in f else ""))
    if not r.ok:
        print(f"// note: {sum(d.severity == 'error' for d in r.diags)} error(s); run `aleron check`", file=sys.stderr)
    return 0 if r.ok else 1


def cmd_build(a) -> int:
    code, r = build(_read(a.file), a.file)
    if code is None:
        _report(r, a.file, False)
        return 1
    out = a.output or a.file.rsplit(".", 1)[0] + ".py"
    with open(out, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"wrote {out}")
    return 0


def cmd_run(a) -> int:
    from .launch import run
    for name, values, sep in (("ALERON_ALLOW_NET", a.allow_net, ","), ("ALERON_ALLOW_DIR", a.allow_dir, os.pathsep),
                              ("ALERON_ALLOW_ENV", a.allow_env, ","), ("ALERON_ALLOW_LIB", a.allow_lib, ",")):
        if values:
            os.environ[name] = sep.join(filter(None, [os.environ.get(name), *values]))
    if a.trust_extern:
        os.environ["ALERON_TRUST_EXTERN"] = "1"
    if a.module:
        from .launch import run_module
        return run_module(a.module, a.rest)
    if a.code is not None or a.file == "-":
        from .launch import run_text
        return run_text(a.code if a.code is not None else sys.stdin.buffer.read().decode("utf-8", "replace"), a.rest)
    return run(a.file, a.rest)


HINTS = {
    "Diverged": "lower the learning rate; check log/sqrt/division of values that can be 0 or negative",
    "IndexError": "a slice or index is outside the data: check the loop bounds against rows(x)",
    "RuntimeError": "a size known only at run time (`?`) did not match: check the data file's shape",
    "ExternError": "fix the Python function, or its extern declaration in the .ale file, so that the two agree",
}


def _runtime_error(ex: Exception, file: str, gen: str, code: str) -> None:
    """Report a run-time failure at the .ale line (and call path) instead of a Python traceback."""
    from .diagnostics import split_line
    lines = code.splitlines()
    path = []
    tb = ex.__traceback__
    while tb is not None:
        f = tb.tb_frame
        if f.f_code.co_filename == gen:
            kl = 0
            for i in range(min(tb.tb_lineno, len(lines)) - 1, -1, -1):
                m = re.search(r"# @L(\d+)$", lines[i])
                if m:
                    kl = int(m.group(1))
                    break
            used, kl = split_line(kl)
            path.append((f.f_code.co_name, used or file, kl))
        tb = tb.tb_next
    path = [p for p in path if p[0] not in ("<module>", "<lambda>")]
    where, line = (path[-1][1], path[-1][2]) if path else (file, 0)
    src = _read(where).splitlines()
    msg = str(ex).strip().splitlines()[0] if str(ex).strip() else ""
    print(f"{where}:{line}: runtime error: {type(ex).__name__}: {msg}", file=sys.stderr)
    if 0 < line <= len(src):
        print(f"  {src[line - 1].strip()}", file=sys.stderr)
    if len(path) > 1:
        print("  call path: " + " -> ".join(f"{n} ({'' if w == file else os.path.basename(w) + ' '}line {l})"
                                            for n, w, l in path), file=sys.stderr)
    hint = HINTS.get(type(ex).__name__)
    if "Target" in str(ex) and "out of bounds" in str(ex) or "target" in str(ex).lower() and "class" in str(ex).lower():
        hint = ("a label is >= the number of classes: the last Linear must output as many classes as the "
                "largest label + 1 (look at the label column of the data)")
    if hint:
        print(f"  hint: {hint}", file=sys.stderr)


def cmd_explain(a) -> int:
    code = a.code.upper()
    if code not in CODES:
        print(f"unknown code {code}; known: {', '.join(CODES)}")
        return 1
    print(f"{code}: {CODES[code]}")
    return 0


def cmd_builtins(a) -> int:
    print("// functions")
    for name, (_, doc, effect) in BUILTINS.items():
        print(doc + (f"   uses {{{effect}}}" if effect else ""))
    print("// layers (model fields)")
    for _, (_, _, _, doc) in LAYERS.items():
        print(doc)
    return 0


def cmd_guide(a) -> int:
    from pathlib import Path
    here = Path(__file__).resolve().parent
    topics = sorted(p.stem for p in (here / "guide").glob("*.md"))
    if not a.topic:
        print((here / "GUIDE.md").read_text(encoding="utf-8"), end="")
        return 0
    names = topics if "all" in a.topic else a.topic
    bad = [t for t in names if t not in topics]
    if bad:
        print(f"unknown topic {bad[0]!r}; topics: {', '.join(topics)}, all")
        return 1
    print("\n".join((here / "guide" / f"{n}.md").read_text(encoding="utf-8") for n in names), end="")
    return 0


def cmd_mcp(a) -> int:
    from .mcpserver import serve
    return serve()


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    import argparse
    p = argparse.ArgumentParser(prog="aleron", description="Aleron: a language for AI-written ML code",
                                epilog="New to Aleron? Run `aleron guide` first: the whole language on one page.")
    p.add_argument("-V", "--version", action="version", version=f"Aleron {__version__}, Python {sys.version.split()[0]}")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (("check", cmd_check, "type/shape/effect check without running"),
                            ("sig", cmd_sig, "print the interface: models, apis, fn signatures")):
        s = sub.add_parser(name, help=help_)
        s.add_argument("file", nargs="+" if name == "check" else None)
        s.add_argument("--json", action="store_true")
        if name == "check":
            s.add_argument("--types", action="store_true", help="also print every local's inferred type")
            s.add_argument("--github", action="store_true", help="findings as annotations of GitHub Actions")
        s.set_defaults(fn=fn)
    s = sub.add_parser("from-python", help="translate a PyTorch script to Aleron and check it (errors at the .py lines)")
    s.add_argument("file")
    s.add_argument("-o", "--output", help="the .ale file to write (default: next to the .py)")
    s.add_argument("--json", action="store_true")
    s.add_argument("--allow-net", action="append", metavar="HOST",
                   help="a host the program may connect to (`localhost`: the other programs of this machine); repeatable")
    s.set_defaults(fn=cmd_from_python)
    s = sub.add_parser("build", help="transpile to Python")
    s.add_argument("file")
    s.add_argument("-o", "--output")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("run", help="check and run a program (.ale, or a checked and fenced-in .py): aleron run [--allow-...] FILE [ARGUMENTS]")
    s.add_argument("file", nargs="?")
    s.add_argument("-m", dest="module", metavar="MODULE", help="a module of this folder, `pytest` or `unittest`: aleron run -m pytest [ARGUMENTS]")
    s.add_argument("-c", dest="code", metavar="CODE", help="a Python program as a text; FILE `-`: one that comes in (aleron run - <<'E')")
    s.add_argument("--allow-net", action="append", metavar="HOST", help="a host the program may connect to; repeatable")
    s.add_argument("--allow-dir", action="append", metavar="DIR",
                   help="a folder besides the working folder it may use; repeatable")
    s.add_argument("--allow-env", action="append", metavar="NAME", help="a variable of the environment it may read; repeatable")
    s.add_argument("--allow-lib", action="append", metavar="NAME",
                   help="a library with native code that opens files by itself (h5py, cv2, ...) that it may use; repeatable")
    s.add_argument("--trust-extern", action="store_true", help="run extern Python without the safety checks of its code")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("explain", help="explain an error code")
    s.add_argument("code")
    s.set_defaults(fn=cmd_explain)
    s = sub.add_parser("builtins", help="list builtin functions and layers")
    s.set_defaults(fn=cmd_builtins)
    s = sub.add_parser("guide", help="print the one-page language reference (read this before writing Aleron)")
    s.add_argument("topic", nargs="*", help="topics for details (listed at the end of the guide), or all")
    s.set_defaults(fn=cmd_guide)
    s = sub.add_parser("mcp", help="serve `check` and `explain` to AI agents as an MCP server (stdio)")
    s.set_defaults(fn=cmd_mcp)
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if argv[:1] == ["run"]:                  # what comes after the program is the program's
        k = 1
        while k < len(argv) and argv[k][:1] == "-" and argv[k] not in ("-m", "-c", "-"):
            k += 2 if argv[k].startswith("--allow-") and "=" not in argv[k] else 1
        k += 2 if argv[k:k + 1] in (["-m"], ["-c"]) else 1
        if not (argv[k - 1:k] or [""])[0].endswith(".ale"):
            argv, rest = argv[:k], argv[k:]
    a = p.parse_args(argv)
    if a.cmd == "run":
        a.rest = rest
        if not a.file and not a.module and a.code is None:
            p.error("run what?")
    return a.fn(a)
