"""What a program imports from its own folder: source files that the safety checks (pysafe.py) have read, and nothing else.

No compiled file (`x.pyc`, `__pycache__`, `x.pyd`): it need not be what the source next to it says. A file that nothing
in the program names, which a check of the program therefore has not seen, is checked when it is imported.
"""
from __future__ import annotations

import os
import sys

from . import guard


def cores() -> int:
    try:
        with open("/proc/cpuinfo") as f:
            lines = [x.split(":")[1] for x in f if x.startswith(("physical id", "core id"))]
        return len(set(zip(lines[::2], lines[1::2]))) or os.cpu_count() or 1
    except Exception:
        return os.cpu_count() or 1


def install(sources: dict, folder: str) -> None:
    """sources: the text of the files that were checked. folder: where the program is."""
    ext = sys.modules["_frozen_importlib_external"]
    Spec = sys.modules["_frozen_importlib"].ModuleSpec
    known = {os.path.normcase(p): text for p, text in sources.items()}
    real = os.path.realpath
    own = [real(d) for d in {os.path.abspath(d) for d in (folder, ".", *guard.allowed_dirs())}]
    python = [d for d in {sys.prefix, sys.base_prefix, os.path.dirname(os.path.abspath(__file__))} if d not in own]

    def vet(at) -> tuple:
        """(the text of this file, what is wrong with it)"""
        with open(at, encoding="utf-8-sig") as f:
            text = f.read()
        n = os.path.normcase(at)
        if known.get(n) != text:
            from .pysafe import safety_checks
            bad = [d for d in safety_checks(text, guard.allowed_hosts()) if d.severity == "error"]
            if bad:
                return text, f"{at}:{bad[0].line}: {bad[0].code} {bad[0].msg}"
            known[n] = text
        return text, None
    guard.vet = guard.hidden_in(vet)

    class Loader(ext.SourceFileLoader):
        def get_code(self, name):
            text, bad = vet(self.path)
            if bad:
                raise ImportError(bad)
            return compile(text, self.path, "exec", dont_inherit=True)

    class Finder:
        def __init__(self, at):
            self.at = at

        def find_spec(self, name, target=None):
            at = os.path.join(self.at, name.rpartition(".")[2])
            if os.path.isfile(f := os.path.join(at, "__init__.py")):
                return ext.spec_from_file_location(name, f, loader=Loader(name, f), submodule_search_locations=[at])
            if os.path.isfile(f := at + ".py"):
                return ext.spec_from_file_location(name, f, loader=Loader(name, f))
            if os.path.isdir(at):
                spec = Spec(name, None, is_package=True)
                spec.submodule_search_locations = [at]
                return spec
            return None

        def invalidate_caches(self):
            pass

    def hook(path):
        if not any(guard.beneath(path, d) for d in python):
            at = real(path or ".")
            if any(guard.beneath(at, d) for d in own):
                return Finder(at)
        raise ImportError

    class Threads(ext.SourceFileLoader):
        """joblib (scikit-learn, LightGBM) works with threads, as no program may start processes."""
        def exec_module(self, module):
            super().exec_module(module)
            if self.name == "joblib.parallel":
                module.DEFAULT_BACKEND = module.DEFAULT_PROCESS_BACKEND = "threading"
                module.BACKENDS.update(dict.fromkeys(("loky", "multiprocessing"), module.BACKENDS["threading"]))
            else:                            # (it would start a program that counts them)
                module.physical_cores_cache = cores()

    class Joblib:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name in ("joblib.parallel", "joblib.externals.loky.backend.context") and (s := ext.PathFinder.find_spec(name, path)):
                s.loader = Threads(name, s.origin)
                return s
            return None

    sys.meta_path.insert(0, Joblib)
    sys.path_hooks.insert(0, hook)
    for p in list(sys.path_importer_cache):
        try:
            sys.path_importer_cache[p] = hook(p)
        except ImportError:
            pass
