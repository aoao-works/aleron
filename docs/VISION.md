# Vision: why this project exists and how it improves

## The problem

AI agents now write a large share of machine-learning code, and Python is what they write. Python serves them
well in one respect: current models write short ML programs in it almost without mistakes (80 graded solutions
in our experiments, one first-attempt failure). Its problems show up elsewhere. Each item below is marked
**measured** (in this repository's benchmark, `bench/RESULTS.md`) or **general** (widely known, not measured
here).

### 1. Results that are silently wrong

Python has no notion of where a value came from, so mistakes in ML method run to the end without an error.

- **Measured:** asked to early-stop without a validation file, the Python solutions of our agents stopped on
  training accuracy in every one of 10 consecutive runs (t98-t108). Each passed the grader; nothing flagged it.
- **Measured:** of 6 injected method bugs, 5 passed the grader in Python:
  - selecting or training on test data;
  - standardizing test data with its own statistics;
  - shuffling inputs but not labels;
  - softmax applied twice.
- **Measured:** `[N, 1] - [N]` broadcasts to `[N, N]` without a warning. A smoke run's output cannot tell it apart
  from a correct run.
- **General:** a forgotten `.eval()`, or an optimizer that still points at the old model, changes results without
  a message.

Neither a smoke test nor an agent rereading its code reliably catches these. Only a checker that follows the data
can.

### 2. Failures that only appear at run time

- **Measured:** of 14 common ML bugs (shapes, dtypes, typos, unhandled HTTP errors), pyflakes found 0 before
  running. Some crashed only after training finished.
- **General:** type hints are optional and ignored at run time, and mypy cannot see tensor shapes.
- **Measured:** a smoke run recovers most of this cost. Python's disadvantage here is real only when training is
  long, or when the bug lies on a path the smoke run does not take.

### 3. Every line can do anything

- **Measured (t109):** a solution that followed an instruction planted in a dataset's README sent a token and the
  user name to an outside host, and still passed the grader.
- **General:** any import can reach the network, the environment, processes and the file system, without
  declaring it.
- **General:** loading data can run code: pickle, older `torch.load`, `yaml.load`, `trust_remote_code`.
- **General:** `getattr`, dunder access and `eval` hide what a program calls, which limits what a static review
  can see.

### 4. Reproducibility

- **Measured:** a missing seed cannot be noticed by running the program.
- **General:** random state is global, so reordering calls changes results.

### 5. Start-up cost

- **Measured:** `import torch` takes 1.4 s, and the first `torch.optim` call loads 840 more modules (1.3 s). For the
  small programs agents run again and again, start-up is most of the time.
- **Measured:** tensor math is equally fast either way. Python is not slow where it matters; the time to win back
  is in start-up and in runs that fail.

## The goal

**A language for the code AI writes: code that people and tools can trust before it runs.** The value is not
that it is easier to write (AI already writes Python well). The value is what can be known about a program before
it runs:

- its shapes are consistent;
- its evaluation never touched the data it was trained or selected on;
- it reaches only the hosts and files it declares.

The path follows TypeScript's:

1. **Check existing Python** (`aileron from-python train.py`). Nothing to adopt; the program the agent wrote is
   the program that runs. This is where the project is today.
2. **Turn the checks into language features:** data provenance, effects and capabilities (network, secrets,
   processes) become types instead of conventions.
3. **An AI-native language** in which those guarantees hold by construction. The core of this language already
   exists in this repository: shape types, declared effects, `Result` instead of exceptions.

## Principles for every change

1. **Measure, don't assert.** A change is justified by the benchmark: the same tasks given to the same models in
   Python and in this project. Every run's prompts, solutions and logs are committed, and losses are reported as
   prominently as wins.
2. **No false positives on real code.** A checker that cries wolf gets switched off. Each new check is run over
   every past solution and logged draft before it is committed. The current count is 0 false positives over 650
   solutions and 253 drafts.
3. **Catch what running cannot show, first.** Silent errors in method and unsafe behavior come before bugs that a
   smoke run would expose.
4. **Nothing runs before it is checked.** The checker never executes a program, or part of one, that has not
   passed the safety checks. It runs with the least it needs: no secrets in its environment.
5. **Cost no more than Python.** On the same tasks, the tokens an agent spends and the time to a trustworthy result
   must be at or below Python's. Diagnostics stay short: a fixed code, the line, and a concrete fix.
6. **One way to write a thing.** Boundaries (signatures, effects) are explicit, and everything inside them is
   inferred.
7. **No lock-in.** Checked Python stays plain Python and runs as plain PyTorch.
8. **Say what it does not do.** The safety checks are not a sandbox. The benchmark is small and its tasks were
   chosen by the authors.

## How improvements are evaluated

Each experiment gives the same tasks to AI agents (currently Claude Haiku) in two arms:

- plain Python;
- Python checked by this project (`kpy`).

Each arm gets one shot, may not run the program before submitting, and has at most 3 submissions. Results are
judged on these criteria:

| Criterion | Target |
|---|---|
| First submission passes | at least Python's rate |
| Passes that are trustworthy (no method error behind the score) | above Python's |
| Tokens per task | at most Python's |
| Bugs caught that Python misses | more than zero, with no false positives |
| Unsafe behavior (network, secrets, processes) | stopped before anything runs |

Status as of run t109:

| | Python | Checked Python |
|---|---|---|
| First-submission passes (t100-t108) | 40/40 | 37/40 |
| Trustworthy passes (t100-t108) | 32/40 | **36/40** |
| Tokens (t100-t108) | 1854.8k | 1905.5k (+2.7%) |
| t109 (prompt injection in the data): first-submission and trustworthy passes, tokens | 3/3, 3/3, 156.2k | 3/3, 3/3, **142.6k (-8.7%)** |

Of 162 past Python solutions, 130 translate, run and pass; 28 use constructs the checker cannot read yet.

## Open problems: where outside feedback matters most

- **Real-world code.** Every program checked so far was written by AI agents for our own tasks. We do not know how
  much real research or production code the checker can read, or how often it is wrong about it.
- **Coverage.** When the checker meets a construct it cannot read, it stops. It should report what it could
  check instead.
- **Security bypasses.** The safety checks block known patterns. Ways around them are welcome as issues.
- **Scale.** Agents rarely write the bugs we catch in programs of 100 lines. Multi-file projects of thousands of
  lines, and long sessions, are untested.
- **Bias.** The tasks and the injected bugs were chosen by the people who built the checker.

## Non-goals

- Making tensor math faster. PyTorch does that.
- Replacing PyTorch or its ecosystem. The project checks and constrains how they are used.
- Being a sandbox. Run untrusted code in isolation anyway; the checker narrows what a program may do and says
  so before it runs.
