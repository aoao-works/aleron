"""`python bench/ale.py check f.ale` runs this repository's Aleron, whatever folder it is started in and whatever
`aleron` is installed in the Python that runs it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path[:] = [p for p in sys.path if p != str(Path(__file__).resolve().parent)]
import aleron  # noqa: E402
assert Path(aleron.__file__).resolve().parent.parent == Path(__file__).resolve().parent.parent
from aleron.__main__ import main  # noqa: E402

sys.exit(main())
