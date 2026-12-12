# Aleron design

> Aleron is a programming language for machine-learning code that **AI writes, reads, fixes and runs**.
> The Aleron compiler does all the checking; a backend (PyTorch, or the bundled numpy implementation) does the
> computing. Aleron compiles to Python. `aleron from-python` applies the same checks to ordinary PyTorch code.

[日本語版](ja/DESIGN.md)

## 1. Purpose

When AI writes ML code in Python, it spends tokens and time on these things:

- finding a shape mismatch only by running the program, then reading a long traceback to fix it;
- reading into implementations to learn what a function does (its side effects, the shapes of its tensors);
- choosing among many ways to write the same thing, so its output varies;
- handling failures that arrive as exceptions, so the signature does not show what can go wrong.

Aleron replaces all of this with **a compiler that answers before anything runs, briefly and precisely**.

## 2. What changed

Many existing languages compromise because writing things out is tedious for people.

| Compromise for humans | Reason | Decision when AI writes the code |
|---|---|---|
| Types may be omitted | tedious to write | **Explicit at boundaries** when they help; inferred inside (see P1) |
| Failures are thrown as exceptions | error handling is tedious | **Failures are values** (`Result`) |
| Implicit conversions | tedious to write out | **Forbidden**: `Int + Float` is an error |
| Randomness, I/O and network usable anywhere | freedom | **Effects are part of the signature** |
| Many ways to write the same thing | personal taste | **One way to write a thing** |
| Error messages are prose for people | people read them | **Fixed codes, JSON, and a concrete fix** |

Strictness that human-oriented languages could not sell is normal for a language that AI writes.

## 3. Principles

### P1. Explicit at the boundary, inferred inside
- `let` infers types inside functions.
- Parameter and return types used to be required, so that **reading a signature is enough to use a function**.
  The benchmark (bench/RESULTS.md) showed that writing them made the agent compute shapes in its head every
  time, and that this thinking was most of its cost over Python. Both may now be omitted:
  - an omitted return type is inferred from the body;
  - a function with omitted parameter types is **checked again for each set of argument types it is called
    with** (as a template). Shape errors are still found before running, reported at the line inside the
    function and at the call site;
  - written types are a contract that every call must keep.

### P2. Known before running
Before running, the compiler checks:

- **shapes**: tensor dimensions are part of the type (`Tensor[f32, B, 784]`), including symbolic dimensions such
  as `B`;
- **dtypes**: mixing `f32` and `i64` is an error where it happens;
- **effects**: the side effects a function uses (I/O, network, training updates) are found from its body and
  passed on to its callers. A written `uses {...}` is a contract, and `uses {}` means pure;
- **exhaustiveness**: a `match` without both `ok` and `err` is an error;
- **resources**: parameter counts and memory are shown before running.

An ML run takes minutes or hours. An immediate answer from the compiler is the most valuable thing it can give
an agent.

### P3. Side effects are in the signature
```aleron
fn fit(m: MLP, x: Tensor[f32, N, 16], y: Tensor[i64, N], epochs: Int) -> Float uses {io, train}
```

| Effect | Meaning |
|---|---|
| `io` | printing to standard output |
| `fs` | reading and writing files |
| `train` | updating model parameters (`step`) |
| `net("host")` | network access to that host |

- **Randomness is not an effect.** Every function that uses randomness takes a required `seed` argument instead.
  Such functions stay pure, and every run reproduces.
- Effects propagate to callers. The effects of `main` (shown by `aleron sig`) say **what the whole program can
  do, down to the hosts it can contact**.

### P4. Failures are values (no exceptions, no null)
```aleron
match fetch() {
  ok(body) => print(body)
  err(e) => print("failed:", e)
}
```
- An operation that can fail returns `Result[T, E]`.
- `?` passes an error to the caller (the function must itself return a `Result`).
- A `match` with a missing arm is a compile error.

### P5. One way to write a thing
- Loops are `for i in a..b` (and `for x in list`).
- No implicit conversions (`float(x)`).
- No shadowing: within a function, a name has one meaning.
- Layers always state input and output: `Linear(784 -> 256)`.

Agents' output varies less, and diffs are easier to read.

### P6. Diagnostics are an API
```
mlp.ale:9 E0301 `m.fc` is Linear(21632 -> 10): last dim must be 21632; got: [B, 32, 26, 26]; fix: insert `flatten` before `m.fc`: ... |> flatten |> m.fc
```
- An AI reads them, so they are short: one line each, the same mistake on several lines told once (`x.py:3,8 E0101 ...`), no counts, no
  folder names. An error while running is three lines instead of a traceback: where and what, the line with the numbers and
  sizes it used (never the text of a value, which may come from a file), and the lines that called it.
- Codes are fixed (`E0301` is always a shape mismatch); `aleron explain E0301` explains one.
- `--json` prints the same diagnostics for machines.
- Where possible a **concrete fix** is given, which an agent can apply without guessing.
- Messages are in English: fewer tokens, and every model reads them reliably.

### P7. Capabilities make running safe
- Network access is declared per host: `net("api.example.com")`.
- Access to an undeclared host is rejected when the program is compiled if the URL is a literal, and at run time
  if the URL is built at run time.
- When an agent runs code on its own, what the code can do is visible in the code, and can be limited.
- `aleron from-python` follows the same idea: it runs safety checks (`aleron/pysafe.py`, E07xx) **before any part
  of a Python program runs**. Code written by AI can be steered by a prompt injection, or by a careless fix, into
  sending secrets out, running shell commands, or loading code from data. A program stopped by these checks is
  neither translated nor run by the probe that learns its data's shapes.
  - Allowed hosts are loopback (while it runs: what the program itself listens on) and hosts given with `--allow-net HOST`. A URL built at
    run time is an error, because nobody can see where it sends data.
  - The probe (a child process that runs the data preparation to learn shapes) runs only after the safety checks
    pass, with only the environment variables Python needs (no API keys).
  - What ML programs do every day is allowed: reading and writing data in the working folder, `torch.save`,
    `torch.load(weights_only=True)`, `json`, calls to a loopback API. There are 0 false positives over 650 past
    solutions and 253 drafts.

### P8. Readable from signatures alone
`aleron sig` prints only the interface, without implementations, along with each model's parameter count. An
agent reads `aleron sig` first and opens only the implementations it needs.

### P9. Ride the existing ecosystem (checking and running are separate)
Aleron compiles to Python. Generated code calls the backend through `aleron.runtime`.
- The Aleron compiler checks.
- A backend runs:
  - `torch`: PyTorch (CPU / GPU, autograd, optimizers);
  - `numpy`: a small bundled autograd that implements only Aleron's builtins and layers, with gradients tested
    against numerical differentiation;
  - by default torch if it can be imported, otherwise numpy; `ALERON_BACKEND=torch|numpy` fixes the choice.
- The language's meaning does not depend on the backend: either one gives the same checking guarantees.
- The generated `.py` is readable, for debugging and for working with existing code.
- **Python functions can be called with types**:
  `extern "lib.py" { fn f(x: Tensor[f32, N, 4]) -> Tensor[f32, N] uses {} }`. This is the way out when Aleron
  lacks something (reading text or images).
  - The checker parses the Python file without running it, and checks that each function exists and takes the
    declared number of arguments.
  - At run time, the values Python returns are checked against the declared types (rank, each dimension, dtype
    kind) before Aleron uses them. The boundary is guaranteed, so static checks beyond it still hold.
  - Effects inside Python cannot be inferred, so `uses` is required (`uses {}` for pure computation). The
    declaration is trusted, and `aleron sig` marks such functions as unchecked Python.
  - Gradients do not pass through Python: models live in Aleron; Python prepares data and evaluates.
- `save_model(m, "m.npz")` and `load_model(MLP, "m.npz")` save and load weights in the names and layout of
  PyTorch's `state_dict` (a Linear weight is `[out, in]`). Either backend reads what the other wrote, and
  PyTorch can use the file directly. Loading compares each name and shape, and returns `err` naming the weight
  and the shape it should have.

### On token efficiency
The goal is not "as short as possible". Symbol-heavy languages split into more tokens and are misread more often.
- Keywords are short and familiar (`fn`, `let`, `for`, `match`).
- The pipe `|>` writes a straight chain of steps without intermediate variables.
- What is cut is not characters but the tokens spent **reading implementations, running and failing, and
  deciphering errors**.

## 4. The language

### 4.1 Types
| Type | Description |
|---|---|
| `Int`, `Float`, `Bool`, `Str`, `Unit` | scalars |
| `Tensor[dtype, d1, d2, ...]` | tensors; dtype is `f32` `f64` `i64` `i32` `bool`; `Tensor[f32]` is rank 0 |
| `Result[T, E]` | success (`ok(v)`) or failure (`err(e)`) |
| `List[T]` | values of one type. In `var h = []` the item type comes from the first `push`; `h = push(h, x)` returns a new list; `h[i]`, `h[a..b]`, `h[a:]`, `len(h)`, `max/min/sum/mean(h)`, `for x in h` |
| `Dict[K, V]` | keys `Int`, `Str` or `Bool`, values of one type. `var d = dict_new()` takes its types from the first `dict_put`; `d = dict_put(d, k, v)` returns a new dict; `dict_get(d, k)` is a `Result`; `dict_has`, `dict_remove`, `dict_keys`, `dict_values`, `len(d)` |
| `Optim[M]` | an optimizer of model `M` |
| model names | defined with `model` |
| struct names | records: `struct Point { x: Float, y: Float }`, created with `Point(x=1.0, y=2.0)` (every field, by name), read with `p.x` |
| enum names | sum types: `enum Shape { Circle(Float), Rect(Float, Float), Empty }`, created with `Shape.Circle(1.0)` or `Shape.Empty`, read with an exhaustive `match` (`Circle(r) => ...`) |

A dimension is an integer, a symbol (`B`, `N`), a constant (`SIDE` from `const SIDE = 12`), or an expression of
them (`T*D`, `H+2`, `SIDE / 2`, where `/` must divide exactly). Symbols in a signature are **bound to concrete
values at each call** and carried into the return type.

```aleron
fn forward(m: MLP, x: Tensor[f32, B, 784]) -> Tensor[f32, B, 10]
// forward(m, randn([32, 784], seed=0)) has type Tensor[f32, 32, 10]
```

Inside a function, symbols from parameter shapes can be used as `Int` values (`zeros([B, 10])`).

### 4.2 Models
```aleron
model CNN {
  conv1: Conv2d(1 -> 16, k=3, pad=1)
  pool:  MaxPool2d(2)
  fc:    Linear(16*14*14 -> 10)
}
```
| Layer | Input → output |
|---|---|
| `Linear(i -> o)` | `[..., i]` → `[..., o]` |
| `Conv2d(i -> o, k=K, stride=1, pad=0)` | `[N, i, H, W]` → `[N, o, (H+2p-K)/s+1, ...]` (floored for numbers, as in PyTorch; must divide for symbols) |
| `MaxPool2d(k)` | `[N, C, H, W]` → `[N, C, H/k, W/k]` (an error if it does not divide) |
| `Embedding(v -> d)` | `Tensor[i64, ...]` → `Tensor[f32, ..., d]` |
| `LayerNorm(d)` | `[..., d]` → `[..., d]` |

- A field can hold another model (models nest).
- A model is created with `MLP(seed=0)`; `seed` is required.
- A model is not callable. The forward pass is an ordinary function, so signatures show which functions use which
  models.

### 4.3 Functions and control flow
```aleron
fn fit(m: MLP, x: Tensor[f32, N, 16], y: Tensor[i64, N], epochs: Int) -> Float uses {io, train} {
  let opt = adam(m, lr=0.01)
  var last = 0.0
  for e in 0..epochs {
    last = step(opt, cross_entropy(forward(m, x), y))
    if e % 50 == 0 {
      print("epoch", e, "loss", last)
    }
  }
  last
}
```
- `let` is immutable, `var` is mutable. This is the strict style, `fn`: a value has one owner, and a list or dict
  given to another name is a copy. In a `def` and in top-level statements, the Python style, names are assigned
  without `let`, and lists and dicts are shared and changed in place.
- A block's last expression is its value; `if` and `match` are expressions.
- `x |> f(a)` means `f(x, a)`. A line starting with `|>` continues the previous line.
- `while cond { ... }` repeats while `cond` (a `Bool`) is true; `break` leaves it.
- Text: `str_split`, `str_join`, `str_trim`, `str_lower`, `str_upper`, `str_contains`, `str_starts_with`,
  `str_ends_with`, `str_replace`, `str_find`, `str_slice`, `str_lines`, `len(s)`; `parse_int` and `parse_float`
  return a `Result`. Every function is listed by `aleron builtins`.

### 4.4 External APIs
```aleron
api Meteo at "https://api.open-meteo.com" {
  get forecast(latitude: Float, longitude: Float, current: Str) -> Result[Str, Str] = "/v1/forecast"
}
```
- A declared API is called as a typed function: `Meteo.forecast(latitude=35.68, ...)`.
- Calling it adds the effect `net("api.open-meteo.com")`.

### 4.5 Python's spelling
Models have read far more Python than Aleron, so the language accepts Python's spelling wherever it means the same:
`def f(x):` with indented blocks, statements at top level as the program, variables without `let`, `#` comments,
comprehensions, conditional expressions, f-strings, method calls, `xs.append(x)`, `d[k] += 1`. In this spelling the
words mean what they mean in Python: `/` of two Ints is a Float, lists are shared, a name may be given a new value.

**Python that Aleron has no form of.** A `.ale` file that is valid Python and uses a class, a generator, a library or
anything else Aleron does not know is not refused: it is checked as Python (`plain.py`: safety, undefined names,
attributes and arguments of the standard library, types) and run as Python behind the fence of 4.6. A program with
Aleron's own forms (`model Net = ...`, `?`, `|>`) is not valid Python and is checked as Aleron only. The other way
round, a type error that only Aleron's own types see in a Python program, and the checks of Python do not, is not
reported: the program runs as Python.

**Python programs as JavaScript.** Such a program is also translated to JavaScript (`pyjs.py`, `pyjslib.py`; the
runtime is `pyrt.js`) when it is likely to run long or took more than 0.4 s the last time. The translator follows which
kinds of values reach each variable, attribute and container until nothing changes, and writes the plain JavaScript
operation where the kinds allow it: an int is a number, or a BigInt past 2^53. A program with anything it has no
translation for stays with Python. A translated program gives up, with an exit code that says how many bytes it has
printed, when an error is not caught or a value is not of a kind that was foreseen; then Python runs the program from the
start without printing those bytes again. 200 of the 280 Python programs in this repository and in a collection of
everyday programs are translated; all print what Python prints.

**Types of Python programs.** `pytypes.py` reads a Python program by abstract interpretation and reports only what
must fail when the line is reached: `"a" + 1`, a missing attribute, a wrong number of arguments, a value that
can only be `None` used as something else. What it cannot decide it says nothing about. Over 448 Python files of
this repository it reports nothing; over 612 files of the standard library, 3. Programs Aleron reads natively in the
Python spelling get it as a second opinion.

**PyTorch's spelling.** A `.ale` file may be PyTorch as it is written every day, with nothing imported (`given.py`
supplies what it uses: `torch`, `nn`, `F`, `math`, `Counter`, ...). `nnstyle.py` reads `nn.Sequential`, `nn.Module`
classes, `optim`, the zero_grad / backward / step lines and `no_grad` as Aleron's models and training, so that shapes are
checked as types and a small program runs without loading PyTorch. What it cannot read makes the file a Python program,
for which `torchlib.py` has the same short forms (`read_csv`, `batches`, `step`, `accuracy`, ...).

**A name that some branches give a value.** Python has no rule for it and programs rely on that (`if cmd == "pay": who =
...`, and later `if cmd == "pay":` again). Native Aleron asks for a value in every branch; where it would refuse a Python
program for that alone, `unset.py` looks again, and reports the use only where no test stands between it and the branches.

**PyTorch beside an Aleron model.** Any tensor function or method Aleron has no rule of its own for is PyTorch's, under
its own name (`torchops.py`). Its result type comes from PyTorch itself, run on tensors without data (the `meta`
device) while checking. Such a program runs on the PyTorch backend.

### 4.6 What a running program may reach
Every program that Aleron runs is taken to be code that nobody has read: an AI wrote it, and the AI may have been
steered by a text it read, or have been careless. Three layers stand between it and the machine; each one is there for
what the one before it misses.

1. **Before it runs**: `pysafe.py` reads the program and every file it imports (E0701-E0711). Nothing of a program with
   a finding runs, not even the probe that learns the shapes of its data.
2. **While it runs**: `guard.py` (and the same rules in `rt.js`) decides on every event that Python reports. An event it
   does not know is refused.
   - *Files*: the working folder only, over links and network paths too; no files that hold secrets. A program writes
     data: no code, no scripts, no documents with macros, nothing over source code, and never the files that steer an AI
     or a build (`CLAUDE.md`, `AGENTS.md`, `pyproject.toml`, `Makefile`, ...), which would carry an attack over to the next
     session. It removes only files that it made itself; a file that was there may get a name that nothing has (the cache
     folder keeps a list of these). The first time that it writes over a file that no program made,
     a copy goes to Aleron's cache folder (`kept`, the last 100; files up to 64 MB), and a note says where.
   - *Network*: only the hosts the **person running it** allows (`--allow-net`), because the hosts a program declares are its
     author's wish. TCP and UDP only. Of this machine, only what the program itself listens on: a proxy, Docker or the
     debugging port of a browser that listens on 127.0.0.1 would carry anything anywhere (`--allow-net localhost` allows them).
   - *Code*: none that is made while running (`exec`, code objects, pickles that call functions, native calls), no
     processes, no look at the frames of other code, and no hook that would see it (`sys.settrace`, `sys.monitoring`, a
     second audit hook); the profiler, which only counts, is let through. When the program ends, what it leaves is dropped
     while the fence still stands — a `__del__` that runs as Python shuts down is inside the fence like any other code.
     `multiprocessing`, `ProcessPoolExecutor` and PyTorch's `DataLoader(num_workers=4)`
     run as threads (`procs.py`): the same results, arguments copied as processes copy them, only no faster. (What such a "process"
     does to a global variable, the program sees.)
   - *Imports*: from its own folder only source files that layer 1 has read: no `.pyc`, no native module, and a file that
     appears while it runs is read first. `aleron` itself is not looked for in the working folder.
   - *The environment*: only the variables Python needs; `--allow-env NAME` adds one.
   - *Libraries* with native code: those on a list (`NATIVE_OK`: NumPy, pandas, scikit-learn, PyTorch, ...), whose native code
     does nothing that Python does not hear of; where one of them does (XGBoost saves a model, PyTorch opens a file), what it is
     given is looked at. Any other (`h5py`, `cv2`, one that nobody has heard of): `--allow-lib NAME`. Of those, the ones that read
     any file or talk to any machine (`NATIVE_FREE`: PyArrow, lxml, ...) are refused to other libraries too where layer 3 has
     no wall for files (Windows, macOS): pandas runs without PyArrow, but reads no Parquet until the person allows it.
   - *What it prints* (`veil.py`): keys, tokens and the passwords of addresses in it are shown as `[secret]`. An AI reads the
     output: a settings file that a program happens to print would hand its keys to the AI and to every log on the way.
     Letters that no font shows (Unicode tags, as which instructions to an AI hide in a page or a file) and the commands of a
     terminal other than colours are left out, and a program that has such letters in it is refused.
   - *The fence itself*: what a program can get hold of (a patched function, the traceback of a refusal, the frame of a task)
     does not lead to what the fence knows: those functions show no closure and no globals, and no code of the program runs
     while one of them works. So even a program that slips past layer 1 has nothing to take apart.
3. **The operating system** (`kernel.py`), for what native code does without Python's knowledge. Linux: Landlock (files),
   seccomp (calls), no new privileges. Windows: no child processes, no libraries from network paths. On both, a program gets at
   most four fifths of the machine's memory, so one that never stops filling a list ends with a `MemoryError` and not with a
   machine that stands still. macOS has nothing here.

What each layer refuses is in the tests (`tests/test_guard.py`) and in `bench/security/run.py`: 75 attacks in Python and 27
in Aleron, all stopped. The limit: on Windows and macOS a *library* with native code that a person allowed, or one of the list
with a fault in it, can open a file that Python does not hear of.

The other half is the agent's own tools: a fence does not help where the AI may also start `python`. Let it run programs
through Aleron only ([SECURITY.md](../SECURITY.md)).

### 4.7 Two engines
A program without tensors can run as Python or as JavaScript (`jsgen.py`, `rt.js`; Node.js with its permission model
on and no environment variables). `engine.py` estimates the loop turns: long programs go to Node.js, short ones stay
in Python, which starts faster. Both print the same; `tests/test_engines.py` compares them.

## 5. Checks (error codes)

| Code | Meaning |
|---|---|
| E0001 | syntax error |
| E0101 | undefined name (with suggestions) |
| E0102 | duplicate name or redefinition |
| E0104 | a `while` loop that never ends (in a Python program) |
| E0201 | type mismatch (no implicit conversion) |
| E0202 | wrong number or names of arguments |
| E0301 | shape (dimension value) mismatch |
| E0302 | rank mismatch |
| E0303 | dtype mismatch |
| E0304 | a dimension that cannot be determined |
| E0305 | a dimension not provably divisible (stride, pool) |
| E0306 | an implicit rank lift makes `[N, 1]` op `[N]` into `[N, N]` (almost always a bug; write `[1, N]` for an intended outer product) |
| E0307 | `cross_entropy` given probabilities (softmax, log_softmax or sigmoid output): softmax applied twice |
| E0401 | an effect used but not declared |
| E0402 | network access to an undeclared host |
| W0403 | an effect declared but not used |
| E0404 | an `extern` function without `uses {...}` |
| E0501 | non-exhaustive `match` |
| E0502 | in a `fn`: assignment to an immutable binding, or a change to a parameter |
| W0108 | a value, or a loop's items, never used |
| W0109 | a `while` loop that can never end |
| W0110 | code that can never run |
| W0111 | an index past the end of a list at the last turn of a `for i in range(...)` loop |
| W0112 | a range that is always empty |
| W0113 | two arguments in each other's place |
| W0503 | a `Result` thrown away as a statement |
| E0601 | training on test data (the loss passed to `step` depends on test data) |
| E0602 | test data transformed with its own statistics |
| E0603 | a decision inside a loop (assignment, break, return) depends on test data: selection or early stopping on the test set |
| W0605 | a decision inside a loop depends on a metric computed on rows the model trains on: early stopping or selection on training data |
| W0606 | the test score uses the model as trained last, after a loop that selected a best epoch |
| W0607 | (`from-python`) Dropout or BatchNorm, but `.eval()` is never called |
| W0608 | `.eval()` after the step inside the loop over batches, and `.train()` not called in it: the next batches train in eval mode |
| W0609 | The label column of a table is also one of the input columns |
| W0610 | A layer that adds nothing: Linear after Linear, or a ReLU on the scores cross_entropy gets |
| W0611 | Standardizing that adds the mean: `(x + mean) / std` |
| W0612 | a training loop that never sets the gradients to zero |
| W0613 | a loss that takes scores gets the output of softmax or sigmoid |
| W0614 | an optimizer that gets no gradients, or that never steps |
| W0615 | inputs and labels shuffled separately |
| W0616 | a scaler (PCA, SMOTE, ...) fitted on all rows before the split, or again on the test rows |
| W0617 | `total += loss` without `.item()` |
| W0618 | an AUC or a log loss of predicted classes |
| W0619 | `softmax`, `log_softmax` or `argmax` over dim 0 of a model's scores `[N, C]`: across the examples instead of the classes |
| W0620 | `F.dropout` in a module without `training=self.training`: units are dropped in `.eval()` too |
| W0621 | gradients clipped after `optimizer.step()`: the clipping does nothing |
| E0604 | predictions and targets in different row orders (only one side shuffled) |
| E0605 | `step(opt, loss)` where the loss does not use the model `opt` was created from |
| E0701 | (`from-python`) runs code from text or files: `eval`, `exec`, `__import__`, `importlib`, pickle-family loads, `torch.load(weights_only=False)`, `np.load(allow_pickle=True)`, unsafe `yaml.load`, `trust_remote_code=True` |
| E0702 | (`from-python`) starts processes or calls native code: `subprocess`, `os.system` and the like, `ctypes` |
| E0703 | (`from-python`) network access to a host not allowed, or to an address computed at run time (`requests`, `urllib`, `socket`, URLs given to `read_csv`, `torch.hub`, hub downloads, a picture in HTML or Markdown whose address is put together) |
| E0704 | (`from-python`) reads secrets or the environment: `os.environ`, `getenv` (not `os.environ.get("PORT", 80)`: it gets the default), the home folder, `~`, `.ssh`, `.aws`, `.env`, key and credential files |
| E0705 | (`from-python`) reaches outside the working folder (absolute paths, `..`), or deletes files that it did not write |
| E0706 | (`from-python`) hides what it calls: computed `getattr`, internals such as `__subclasses__`, `globals()`, `vars()`, `sys.modules` |
| E0707 | SQL put together from values (an injection): give them as parameters |
| E0708 | a key or a password in the source |
| E0709 | the check of TLS certificates turned off |
| E0710 | a web app (Flask, FastAPI, Django) makes what a visitor sends into a page (XSS), a template, the name of a file or the target of a redirect |
| E0711 | a web app open to others: `debug=True` on `0.0.0.0`, a JWT that is not verified, CORS for `*` with credentials |
| W0701 | a password or a key that can be guessed: made by `random`, or kept as a plain hash |
| W0702 | weak protection: `==` on a signature or a password, `mktemp`, `chmod 0o777`, ECB, a fixed IV or salt, too few rounds, `autoescape=False`, a password in a log |
| X0001 | (`from-python`) a construct the translator cannot read yet. Since 0.3 it is no longer an error: the program gets every check of `aleron check` (shapes through PyTorch on the `meta` device included), and a note names the line the translation stopped at |

E06xx are **data-flow checks** (`aleron/flow.py`), run after type checking. They target bugs where types and
shapes are right, the program runs, and only the result is wrong.
- Each value carries which test data it depends on, whether it is a statistic of test data, whether it is a
  probability, and its row order (the `randperm`s applied to it).
- Test data is data read from a file whose path contains `test` or `holdout` (paths built as
  `"data/" + "test.csv"` are followed).
- User functions are analysed per call with the actual arguments, so `load("train.csv")` and
  `load("test.csv")` are told apart.
- Row data carries a lineage: the file it came from, and the row slices (`d[0..640]`, `take(d, p[640..800])`)
  it went through. The lineage that reaches `step` is recorded. If a metric behind a decision in a loop has that
  lineage or an ancestor of it (the same rows), it is W0605. Slices written as different expressions cannot be
  proven to overlap and are not flagged: the check leans towards no false positives.
- Model values carry an identity (the call that created them, or a `copy`) that flows into the tensors computed
  with them. After a loop that trains and selects on a metric, the model is "past its best". Computing a test
  metric with it then is W0606; training again without selection clears this.

**Waiving a finding.** A comment on the line waives what is reported there: `# aleron: ignore` (everything) or
`# aleron: ignore[W0108, E0301]` (those codes). What a program may do (E07xx, W07xx) is never waived by its own text,
because that text may come from whoever the program should be kept from (an instruction planted in a README, followed by
an agent); only the person running it allows more, with `--allow-net`, `--allow-dir`, `--allow-env` or `--allow-lib`.
The number of waived findings is printed (`note: 2 finding(s) waived`), so that a reviewer sees what an agent waived.

## 6. Tools

| Command | What it does |
|---|---|
| `aleron from-python FILE [--json] [--allow-net HOST]` | check a PyTorch program, reporting at its own lines (the program is not run) |
| `aleron check FILE... [--json]` | check Aleron or Python programs, or all those of a folder (not run) |
| `aleron sig FILE [--json]` | print the interface: models, functions, APIs, parameter counts |
| `aleron build FILE [-o OUT]` | generate Python (PyTorch) |
| `aleron run [--allow-net HOST] [--allow-dir DIR] FILE [ARGUMENTS]` | check and run a program: `.ale`, or a `.py` behind the safety checks |
| `aleron -c CODE`, `aleron -`, `aleron FILE.py` | the same for a Python program as a text, one that comes in (a heredoc), a file. What it uses of the standard library it need not import |
| `aleron hook` | a PreToolUse hook for Claude Code: looks at what the agent itself is about to do (`hook.py`, [SECURITY.md](../SECURITY.md)) |
| `aleron run -m MODULE [ARGUMENTS]` | the same for a module of this folder, `pytest` or `unittest` (the files of tests are checked first) |
| `aleron explain CODE` | explain a diagnostic code |
| `aleron builtins` | list builtin functions and layers |
| `aleron guide [TOPIC]` | the one-page language reference for AI agents (shipped in the package) |

Every command also runs as `python -m aleron <command>`.

Run-time errors of `aleron run` are reported not as Python tracebacks but in a few lines: the `.ale` line, the
source line, the call path and a hint (each generated line carries a `# @L<line>` marker). Training stops at the
`step` whose loss becomes nan or inf, instead of continuing for hours.

An agent's typical loop: `aleron sig` for the overview → write → `aleron check --json` → apply the `fix` →
`aleron run`.

## 7. Implementation

```
aleron/
  lexer.py         tokens (newlines are significant except inside brackets)
  parser.py        syntax (pipes become calls here)
  ast.py           syntax tree
  dims.py          symbolic dimensions (equality by polynomial normal form)
  types.py         types
  checker.py       types, shapes, dtypes, effects, exhaustiveness
  scopes.py        variables without `let` / `var`
  own.py           which lists, dicts and structs may be changed in place
  lint.py          certain mistakes in programs that type-check (W0111-W0113)
  flow.py          data-flow checks (test leakage, row order, softmax twice, early stopping on training data)
  builtins.py      builtin functions and layers (the source of `aleron builtins`)
  codegen.py       compilation to Python
  jsgen.py, rt.js  compilation to JavaScript, and its runtime
  launch.py        `aleron run`: the cache of compiled programs, the choice of engine
  pyjs.py, pyjslib.py, pyrt.js   Python programs as JavaScript, and the runtime of these
  engine.py        is a program long enough for Node.js?
  guard.py         what a running program may reach
  kernel.py        the same from the operating system: Landlock and seccomp, or Windows' process rules
  veil.py          what keys and passwords look like
  hook.py          `aleron hook`: what the agent itself is about to do
  procs.py         `multiprocessing` without processes
  local.py         a program's own imports: source files that were checked
  runtime.py       the runtime of generated code (backend choice, Result, capability checks, printing)
  backend_torch.py PyTorch backend
  backend_numpy.py numpy backend (its own autograd)
  plan.py          chooses the backend from the estimated amount of computation
  frompy.py        PyTorch -> Aleron translation for `from-python`
  pyspec.py        rewrites of Python before translation (inlining callbacks, splitting tuples, ...)
  pyprep.py        data preparation that stays Python (`extern`), and the probe that learns its shapes
  pycheck.py       checks of the Python program itself (train/eval modes)
  pysafe.py        safety checks of Python programs (E07xx)
  plain.py         programs that are Python: checked and run as Python
  pylib.py         Python's standard names for Aleron programs
  pytypes.py       mistakes of type in Python programs
  torchops.py      PyTorch's tensor operations for Aleron programs
  diagnostics.py   diagnostics and codes
  cli.py           command line
```

## 8. Left out on purpose

| Left out | Why |
|---|---|
| exceptions, null (in the strict style) | the possibility of failure disappears from signatures |
| implicit conversion, dtype promotion | precision and meaning change silently |
| operator overloading, macros, decorators | meaning cannot be read off the code |
| global mutable state | breaks locality |
| shadowing (in the strict style) | one name with two meanings is easy for an agent to confuse |
| hidden randomness | runs stop being reproducible |

## 9. Roadmap

Done (details in the Japanese version): row slices, `take`, `randperm`, `read_csv`; tuples; named run-time sizes;
axes named by dimension; `copy(m)` snapshots; automatic train/eval mode; multiple files with `use`; indexing and
slicing of any dimension; `const`; `concat`; string interpolation; `shuffle`, `std`; `batches(...)` minibatch
loops; omitted types and inferred effects; automatic backend choice; `aleron guide`; `save_model` /
`load_model`; `extern`; W0503; `List[T]`; safety checks for Python programs.

Next:
- dataset types (`Dataset[Tensor[f32, 1, 28, 28], Tensor[i64]]`);
- estimates of FLOPs and peak memory (with activations) before running;
- devices (CPU / GPU) in types;
- typing API responses from JSON schemas;
- a query API for editors ("the type at this position", "the callers of this function");
- reading more real-world PyTorch: report what can be checked instead of stopping at the first unsupported
  construct.
