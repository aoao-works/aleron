import sys


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "run":      # the fast way: no compiler when nothing changed
        from .launch import run
        return run(sys.argv[2])
    from .cli import main as cli
    return cli()


if __name__ == "__main__":
    sys.exit(main())
