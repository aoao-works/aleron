"""The tests start `python -m aleron` in other folders: it is this one, not an installed one."""
import os
from pathlib import Path

os.environ["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
