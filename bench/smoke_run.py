"""Run a Python program as a smoke test: everything runs end to end, but learning stops after SMOKE_STEPS
optimizer steps (the learning rate is set to 0), so the run stands in for a short trial run.

usage: python bench/smoke_run.py <program.py>   (used by bench/smoke.py)
"""
import os
import runpy
import sys

import torch.optim.optimizer as optimizer

LIMIT = int(os.environ.get("SMOKE_STEPS", "5"))
_count = 0


def _freeze_after_limit(opt, args, kwargs):
    global _count
    _count += 1
    if _count > LIMIT:
        for g in opt.param_groups:
            g["lr"] = 0.0
    return None


optimizer.register_optimizer_step_pre_hook(_freeze_after_limit)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
