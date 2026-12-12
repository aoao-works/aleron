"""Well-known mistakes of PyTorch training code, each one line changed in train.py: which does `aleron check` find
before the program runs? Most of them run to the end and print a plausible number (silent); the others crash, but
only after the data is loaded and the model has started to train.

    python bench/silent/run.py          (-v: what is reported for each)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

# name: (what is changed, what it becomes, what happens in plain Python)
MISTAKES = {
    "no zero_grad": ("        opt.zero_grad()\n", "", "silent: gradients add up over the steps"),
    "loss kept with its graph": ("total += loss.item()", "total += loss", "silent: memory grows each step"),
    "softmax over the batch": ("F.softmax(model(xt), dim=1)", "F.softmax(model(xt), dim=0)", "silent: wrong accuracy"),
    "argmax over the batch": ("probs.argmax(1) == yt", "probs.argmax(0) == yt", "crash, after training"),
    "argmax without a dim": ("probs.argmax(1) == yt", "probs.argmax() == yt", "silent: wrong accuracy"),
    "softmax before cross_entropy": ("out = model(xb)", "out = F.softmax(model(xb), dim=1)", "silent: slow, stalls"),
    "no .eval()": ("model.eval()\n", "", "silent: dropout on when measuring"),
    "functional dropout": ("h = self.drop(F.relu(self.fc1(x)))", "h = F.dropout(F.relu(self.fc1(x)), 0.2)", "silent: dropout on when measuring"),
    "no optimizer step": ("        opt.step()\n", "", "silent: the model learns nothing"),
    "no backward": ("        loss.backward()\n", "", "silent: the model learns nothing"),
    "clipped after the step": ("        nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n        opt.step()\n",
                               "        opt.step()\n        nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n", "silent: no clipping"),
    "inputs shuffled, labels not": ("xb, yb = x[i:i + 32], y[i:i + 32]", "p = torch.randperm(256); xb, yb = x[p][i:i + 32], y[i:i + 32]",
                                    "silent: labels no longer match"),
    "labels [N, 1]": ("loss = loss_fn(out, yb)", "loss = loss_fn(out, yb.view(-1, 1))", "crash"),
    "float labels": ("loss = loss_fn(out, yb)", "loss = loss_fn(out, yb.float())", "crash"),
    "MSE on class ids": ("loss_fn = nn.CrossEntropyLoss()", "loss_fn = nn.MSELoss()", "crash"),
    "layer of the wrong size": ("self.fc2 = nn.Linear(hidden, 2)", "self.fc2 = nn.Linear(hidden * 2, 2)", "crash"),
    "eval() left on in training": ("        opt.step()\n", "        opt.step()\n        model.eval()\n", "silent: dropout off after one step"),
}


def check(path: str) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    out = subprocess.run([sys.executable, "-m", "aleron", "check", path], capture_output=True, text=True, env=env,
                         encoding="utf-8", timeout=600, cwd=os.path.dirname(path))
    return out.stdout.strip()


def main() -> None:
    verbose = "-v" in sys.argv
    base = (HERE / "train.py").read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "train.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(base)
        assert check(p) == "ok", "train.py itself must pass"
        found = 0
        print(f"{'mistake':30}{'in plain Python':36}aleron check")
        for name, (old, new, python) in MISTAKES.items():
            assert base.count(old) == 1, name
            with open(p, "w", encoding="utf-8") as f:
                f.write(base.replace(old, new))
            said = check(p)
            codes = sorted({w.split()[1] for w in said.splitlines() if w.startswith("train.py:")})
            found += bool(codes)
            print(f"{name:30}{python:36}{', '.join(codes) or 'not found'}")
            if verbose and said:
                print("    " + said.replace("\n", "\n    ")[:600])
        print(f"found before running: {found} of {len(MISTAKES)}")


if __name__ == "__main__":
    main()
