import ast

import pytest

from aleron import mllint
from aleron.compiler import analyze


def codes(src):
    return [d.code for d in mllint.check(ast.parse(src))]


@pytest.mark.parametrize("x,y,bad", [
    ("d[:, :20]", "d[:, 19].long()", True), ("d[:, :20]", "d[:, 20].long()", False), ("d[:, :-1]", "d[:, -1].long()", False),
    ("d[:, 1:]", "d[:, 0].long()", False), ("d[:, 1:]", "d[:, 1].long()", True), ("d[:, 1:]", "d[:, -1].long()", True),
    ("d[:, :]", "d[:, 3].long()", True), ("d[:, :5]", "d[:, 2]", False), ("d[:, :n]", "d[:, 2].long()", False),
    ("d[:, :-2]", "d[:, -2].long()", False), ("d[:, :-1]", "d[:, -2].long()", True), ("d[:, :-1]", "d[:, 3].long()", False),
    ("d[:, 2:6]", "d[:, 1].long()", False)])
def test_the_label_among_the_inputs(x, y, bad):
    assert (codes(f"d = load('a')\nx = {x}\ny = {y}\n") == ["W0609"]) is bad
    assert (codes(f"d = load('a')\nx, y = {x}, {y}\n") == ["W0609"]) is bad


def test_layers_that_add_nothing():
    assert codes("m = nn.Sequential(nn.Linear(4, 8), nn.Linear(8, 2))") == ["W0610"]
    assert codes("m = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))") == []
    assert codes("m = nn.Sequential(nn.Linear(4, 2), nn.ReLU())\nloss = F.cross_entropy(m(x), y)") == ["W0610"]
    assert codes("m = nn.Sequential(nn.Linear(4, 2), nn.ReLU())\nloss = F.cross_entropy(head(m(x)), y)") == []


def test_standardizing():
    assert codes("z = (x + x.mean(0)) / x.std(0)") == ["W0611"]
    assert codes("mu, sd = x.mean(0), x.std(0) + 1e-6\nz = (x + mu) / sd") == ["W0611"]
    assert codes("mu, sd = x.mean(0), x.std(0)\nz = (x - mu) / sd\ny = z * sd + mu") == []
    assert codes("x = (a + b) / 2") == []


def test_both_ways_of_running_warn():
    src = ("d = torch.randn(10, 21)\nX = d[:, :20]\ny = (d[:, 19] > 0).long()\ny = d[:, 19].long()\n"
           "m = nn.Sequential(nn.Linear(20, 8), nn.Linear(8, 2))\nprint(F.cross_entropy(m(X), y).item())\n")
    assert {"W0609", "W0610"} <= {d.code for d in analyze(src).diags}


NET = """import torch
import torch.nn as nn
model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)LAST).to("cpu")
opt = torch.optim.Adam(model.parameters())
crit = nn.CrossEntropyLoss()
total = 0
for x, y in loader:
    ZERO
    loss = crit(model(x), y)
    BACK
    STEP
    total += KEPT
"""


@pytest.mark.parametrize("change,want", [
    ({}, []), ({"ZERO": "pass"}, ["W0612"]), ({"BACK": "pass"}, ["W0614"]), ({"STEP": "pass"}, ["W0614"]), ({"KEPT": "loss"}, ["W0617"]),
    ({"LAST": ", nn.Softmax(dim=1)"}, ["W0613"]), ({"ZERO": "for p in model.parameters(): p.grad = None"}, []), ({"ZERO": "model.zero_grad()"}, []),
    ({"STEP": "scaler.step(opt)"}, []), ({"import torch\n": "import torch\nimport engine\n", "BACK": "engine.back(loss)"}, [])])
def test_a_training_loop(change, want):
    src = NET
    for k, v in {**change, **{k: v for k, v in {"ZERO": "opt.zero_grad()", "BACK": "loss.backward()", "STEP": "opt.step()", "KEPT": "loss.item()",
                                                "LAST": ""}.items() if k not in change}}.items():
        src = src.replace(k, v)
    assert codes(src) == want


def test_probabilities_where_scores_belong():
    c = """class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.s = nn.Softmax(dim=1)
    def forward(self, x):
        x = self.a(x)
        return %s
m = M()
loss = F.cross_entropy(m(x), y)
"""
    assert codes(c % "self.s(x)") == codes(c % "F.softmax(x, dim=1)") == codes(c % "torch.softmax(x, -1)") == ["W0613"]
    assert codes(c % "x") == codes(c % "F.log_softmax(x, dim=1)") == []
    assert codes("p = torch.sigmoid(m(x))\nloss = nn.BCEWithLogitsLoss()(p, y)") == ["W0613"]
    assert codes("p = torch.sigmoid(m(x))\nloss = nn.BCELoss()(p, y)") == []
    assert codes("out = m(x)\nloss = F.cross_entropy(out, y)\np = F.softmax(out, 1)") == []
    assert codes("w = F.softmax(m(x), 1)\nloss = F.cross_entropy(m(x), w)") == []


def test_rows_and_labels():
    assert codes("np.random.shuffle(X)\nnp.random.shuffle(y)") == ["W0615"]
    assert codes("np.random.shuffle(X)\nnp.random.seed(0)\nnp.random.shuffle(y)") == codes("random.shuffle(train)\nrandom.shuffle(test)") == []
    assert codes("X = X[torch.randperm(len(X))]\ny = y[torch.randperm(len(y))]") == ["W0615"]
    assert codes("p = torch.randperm(len(X))\nX = X[p]\ny = y[p]") == []


SPLIT = "Xa, Xb, ya, yb = train_test_split(X, y)\n"


@pytest.mark.parametrize("src,want", [
    ("X = StandardScaler().fit_transform(X)\n" + SPLIT, ["W0616"]), ("X, y = SMOTE().fit_resample(X, y)\n" + SPLIT, ["W0616"]),
    ("s = StandardScaler()\n" + SPLIT + "Xa = s.fit_transform(Xa)\nXb = s.transform(Xb)", []),
    ("s = StandardScaler()\nX_train = s.fit_transform(X_train)\nX_test = s.fit_transform(X_test)", ["W0616"]),
    ("s = StandardScaler()\nX_train = s.fit_transform(X_train)\nX_test = s.transform(X_test)", []),
    ("m = RandomForestClassifier()\nm.fit(X, y)\np = m.predict(X)\nprint(roc_auc_score(y, p))", ["W0618"]),
    ("m = RandomForestClassifier()\nm.fit(X, y)\np = m.predict_proba(X)[:, 1]\nprint(roc_auc_score(y, p))", []),
    ("m = LinearRegression()\np = m.predict(X)\nprint(roc_auc_score(y, p))", []),
    ("y = df['t']\nX = df.drop(columns=['id'])", ["W0609"]), ("y = df['t']\nX = df.drop(columns=['id', 't'])", []), ("df = pd.read_csv('a')\ny = df['t']\nX = df", ["W0609"]),
    ("y = df['t']\nX = df.drop('t', axis=1)", []), ("y = df['t']\nX = df.drop(['id', 't'], axis=1).values", []),
    ("y = df.pop('t')\nX = df", []), ("y = df['t']\nX = df.drop(index=[0])", []), ("y = df['t']\ndel df['t']\nX = df", [])])
def test_what_the_test_must_not_show(src, want):
    assert codes(src) == want


def test_a_plain_program_of_pytorch():
    src = NET.replace("LAST", ", nn.Softmax(dim=1)").replace("ZERO", "pass").replace("BACK", "loss.backward()").replace("STEP", "opt.step()").replace("KEPT", "loss.item()")
    assert {"W0612", "W0613"} <= {d.code for d in analyze(src).diags}


DROP = '''import torch
import torch.nn.functional as F
from torch import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(20, 2)

    def forward(self, x):
        return self.fc(CALL)
'''


@pytest.mark.parametrize("call,want", [
    ("F.dropout(x, 0.5)", ["W0620"]),
    ("F.dropout2d(x, p=0.2)", ["W0620"]),
    ("F.dropout(x, 0.5, training=self.training)", []),
    ("F.dropout(x, 0.5, self.training)", []),
    ("F.dropout(x, 0.5, training=True)", []),             # on purpose (Monte Carlo dropout)
    ("nn.functional.dropout(x, **kw)", []),
])
def test_functional_dropout_in_a_model(call, want):
    import ast
    from aleron import mllint
    assert [d.code for d in mllint.check(ast.parse(DROP.replace("CALL", call).replace("**kw", "**{'p': 0.1}")))] == want


LOOP = '''import torch
from torch import nn
model = nn.Linear(4, 2)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
scaler = torch.amp.GradScaler()
for x in [torch.randn(8, 4)]:
BODY
'''


@pytest.mark.parametrize("body,want", [
    ("    opt.zero_grad()\n    model(x).sum().backward()\n    opt.step()\n    nn.utils.clip_grad_norm_(model.parameters(), 1.0)", ["W0621"]),
    ("    opt.zero_grad()\n    model(x).sum().backward()\n    nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n    opt.step()", []),
    ("    scaler.scale(model(x).sum()).backward()\n    scaler.unscale_(opt)\n    nn.utils.clip_grad_value_(model.parameters(), 1.0)\n"
     "    scaler.step(opt)\n    scaler.update()\n    opt.zero_grad()", []),
    ("    model(x).sum().backward()\n    if x.sum() > 0:\n        nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n        opt.step()\n        opt.zero_grad()", []),
])
def test_clipping_after_the_step(body, want):
    import ast
    from aleron import mllint
    assert [d.code for d in mllint.check(ast.parse(LOOP.replace("BODY", body)))] == want


MODES = '''import torch
from torch import nn
model = nn.Sequential(nn.Linear(4, 4), nn.Dropout(0.1), nn.Linear(4, 2))
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for epoch in range(3):
    for x in [torch.randn(8, 4)]:
BODY
'''


@pytest.mark.parametrize("body,want", [
    ("        opt.zero_grad()\n        model(x).sum().backward()\n        opt.step()\n        model.eval()", ["W0608"]),
    ("        model.train()\n        opt.zero_grad()\n        model(x).sum().backward()\n        opt.step()\n        model.eval()", []),
    ("        opt.zero_grad()\n        model(x).sum().backward()\n        opt.step()", []),
    ("        model.eval()\n        model(x).sum()", []),                        # no step in the loop
])
def test_eval_after_the_step_inside_the_batch_loop(body, want):
    import ast
    from aleron import mllint
    assert [d.code for d in mllint.check(ast.parse(MODES.replace("BODY", body))) if d.code == "W0608"] == want


def test_eval_after_the_epoch_loop_is_fine():
    import ast
    from aleron import mllint
    src = MODES.replace("BODY", "        opt.zero_grad()\n        model(x).sum().backward()\n        opt.step()\n    model.eval()")
    assert mllint.check(ast.parse(src)) == []
