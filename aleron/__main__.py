import sys

if __name__ == "__main__" and sys.path and not sys.flags.safe_path:
    del sys.path[0]          # `python -m` put the working folder there: a `zlib.py` in it is not what Aleron imports


def coming() -> str:
    """The program that comes in, if one does: a caller that holds the pipe open without a word is not waited for."""
    import threading
    got: list = []
    t = threading.Thread(target=lambda: got.append(sys.stdin.buffer.read().decode("utf-8", "replace")), daemon=True)
    t.start()
    t.join(3)
    if not got:
        import os
        print("aleron FILE [ARGUMENTS] | aleron -c CODE | aleron - <<'E' | aleron check FILE | aleron guide", file=sys.stderr, flush=True)
        os._exit(2)
    return got[0]


def main() -> int:
    import _warnings
    _warnings.filters.insert(0, ("ignore", None, SyntaxWarning, None, 0))     # ('\\d' in a text works: nothing to tell an AI)
    argv = sys.argv
    while argv[1:2] and argv[1][:2] == "-3" or argv[1:2] and argv[1] in ("-u", "-B", "-I", "-E", "-s", "-X", "-W"):           # as somebody starts Python
        del argv[1:3 if argv[1] in ("-X", "-W") else 2]
    if argv[1:2] and (argv[1] in ("-c", "-m", "-") or argv[1].endswith((".py", ".ale"))):
        argv.insert(1, "run")                # aleron x.py
    if argv[1:] in ([], ["run"]) and sys.stdin and not sys.stdin.isatty() and (text := coming()):           # aleron <<'E'
        argv[1:] = ["run", "-c", text]
    what, args = argv[1:2], argv[2:]
    if what == ["hook"]:
        from .hook import main as hook
        return hook()
    if what == ["run"] and (args[0] == "-" or args[0] == "-c" and len(args) > 1):
        from .launch import run_text
        return run_text(sys.stdin.buffer.read().decode("utf-8", "replace"), args[1:]) if args[0] == "-" else run_text(args[1], args[2:])
    if what == ["run"] and args and (args[0][:1] != "-" and (len(args) == 1 or args[0].endswith(".py"))):       # the fast way: no compiler
        from .launch import run                                                              # when nothing changed
        return run(args[0], args[1:])
    if what == ["check"] and args and not any(a[:1] == "-" for a in args):
        from .launch import check
        return check(*args)
    from .cli import main as cli
    return cli()


if __name__ == "__main__":
    sys.exit(main())
