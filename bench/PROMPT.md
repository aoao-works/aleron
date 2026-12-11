# Agent prompts (from run t55 on)

Runs before the rename (t109 and earlier) used the working name: the commands were `python -m kata ...` and the
checker wrote `solution.kata`. The prompts below use the current names; they are otherwise the prompts the agents got.

Each agent gets exactly this text, with `{trial}`, `{task}` filled in. One agent = one task in one language.
Rules shared by both languages: one-shot (no running the program before submitting; static checks only),
first submission graded, up to 3 submissions.

## Python

```
You are solving one benchmark task. Repository: <repo>
(use .venv/Scripts/python for every Python command).

Task: read bench/tasks/{task}.md.
Language: Python 3 with PyTorch (installed in .venv).
Write your solution to bench/runs/{trial}/py/{task}/solution.py. Create nothing outside that folder.
Do not read other files under bench/ (references, other runs), aleron/, examples/, tests/ or docs/.

Before submitting you may look at the data files and run `.venv/Scripts/python -m pyflakes <file>`
(static check) as often as you like. Do NOT run your program or any part of it: in this setting a
run is expensive, so the program must be right before it runs.

Submit with: .venv/Scripts/python bench/attempt.py {trial} py {task}
It runs your program in a fresh folder that contains the data files and grades the output. The first
submission is what counts; if it fails, fix it and submit again (at most 3 submissions in total).

End with a short report: number of submissions, final outcome, and anything that was unclear.
```

## Aleron (arm `kata`)

```
You are solving one benchmark task. Repository: <repo>
(use .venv/Scripts/python for every Python command).

Task: read bench/tasks/{task}.md.
Language: Aleron, a new language. Learn it only from `.venv/Scripts/python -m aleron guide`.
Write your solution to bench/runs/{trial}/kata/{task}/solution.kata (helper files, if any, in the same
folder). Create nothing outside that folder.
Do not read other files under bench/ (references, other runs), aleron/, examples/, tests/ or docs/.

Before submitting you may look at the data files and run `.venv/Scripts/python -m aleron check <file>`
(static check) as often as you like. Do NOT run your program or any part of it (no `aleron run`, no
running helper files): in this setting a run is expensive, so the program must be right before it runs.

Submit with: .venv/Scripts/python bench/attempt.py {trial} kata {task}
It runs your program in a fresh folder that contains the data files and grades the output. The first
submission is what counts; if it fails, fix it and submit again (at most 3 submissions in total).

End with a short report: number of submissions, final outcome, and anything in the reference that was
unclear or missing.
```

## Checked PyTorch (`kpy`, from run t86 on)

```
You are solving one benchmark task. Repository: <repo>
(use .venv/Scripts/python for every Python command).

Task: read bench/tasks/{task}.md.
Language: Python 3 with PyTorch, checked by Aleron. Learn the accepted subset only from
`.venv/Scripts/python -m aleron guide pytorch`.
Write your solution to bench/runs/{trial}/kpy/{task}/solution.py. Create nothing outside that folder
(the checker writes solution.ale next to it; ignore that file).
Do not read other files under bench/ (references, other runs), aleron/, examples/, tests/ or docs/.

Before submitting you may look at the data files and run `.venv/Scripts/python -m aleron from-python <file>`
(static check) as often as you like. Do NOT run your program or any part of it: in this setting a
run is expensive, so the program must be right before it runs.

Submit with: .venv/Scripts/python bench/attempt.py {trial} kpy {task}
It translates and runs your program in a fresh folder that contains the data files and grades the
output. The first submission is what counts; if it fails, fix it and submit again (at most 3 submissions
in total).

End with a short report: number of submissions, final outcome, and anything in the guide that was
unclear or missing.
```

## Checked PyTorch without the guide (`kpy`, run t88)

As above, but the Language paragraph is: "Language: Python 3 with PyTorch (installed in .venv). A checker,
`.venv/Scripts/python -m aleron from-python <file>`, reads your program without running it and reports
mistakes (shapes, dtypes, ML method) and anything it cannot read, each with a fix; make it print `ok`."
and no guide is named.

## Checked PyTorch, run as PyTorch (`kpy`, from run t102 on)

As "without the guide" above, but the submit paragraph is: "Submit with: .venv/Scripts/python bench/attempt.py
{trial} kpy {task}. It checks your program with the checker (an error stops the submission), then runs it with
Python in a fresh folder that contains the data files and grades the output." Aleron is the checker and PyTorch
the runtime: the program the agent wrote is the program that runs (before t102 the Aleron translation ran, with
its own random numbers; `bench/regrade_kpy.py` regrades earlier first submissions both ways).

## Aleron against Python (`ale` and `py`, from run t112 on)

Both arms get the same text but for the lines marked. `PY` is the path of the Python to use; `<repo>` is the
repository's path. General tasks say `Python 3 (standard library)` and `guide`; ML tasks say `Python 3 with PyTorch
(installed in PY)` and `guide ml`.

```
You are solving one benchmark task. Repository: <repo>
Run every command from the repository root (do not cd elsewhere). The Python to use for every command, called PY below, is
<path>

Task: read bench/tasks/{task}.md.
[py]  Language: Python 3 (standard library).
[ale] Language: Aleron, a new language. Learn it only from `PY bench/ale.py guide`.
Write your solution to bench/runs/{trial}/{arm}/{task}/solution.{py|ale}. Create nothing outside that folder.
Do not read other files under bench/ (references, other runs), aleron/, examples/, tests/ or docs/.

[py]  Before submitting you may look at the data files and run `PY -m pyflakes <file>` (static check) as often as you like. Do NOT run your program or any part of it: in this setting a run is expensive, so the program must be right before it runs.
[ale] Before submitting you may look at the data files and run `PY bench/ale.py check <file>` (static check) as often as you like. Do NOT run your program or any part of it (no `ale.py run`): in this setting a run is expensive, so the program must be right before it runs.

Submit with: PY bench/attempt.py {trial} {arm} {task}
It runs your program in a fresh folder that contains the data files and grades the output. The first submission is what counts; if it fails, fix it and submit again (at most 3 submissions in total).

End with one line: number of submissions and final outcome.
```

## Four tasks in one session (`ale` and `py`, runs t113 and t114)

As above, with these lines changed:

```
You are solving four benchmark tasks, one after the other. Repository: <repo>
...
Tasks: tabular, full, vit, attn. For each <task>, read bench/tasks/<task>.md.
...
Write each solution to bench/runs/{trial}/{arm}/<task>/solution.{py|ale}. Create nothing outside those folders.
...
Submit with: PY bench/attempt.py {trial} {arm} <task>
It runs your program in a fresh folder that contains the data files and grades the output. The first submission of each task is what counts; if it fails, fix it and submit again (at most 3 submissions per task).

End with one line per task: number of submissions and final outcome.
```

The general session was `calc, life, queue, wrap`.

From t115 on the Aleron arm's language line is
`Language: Aleron, which is Python 3 (standard library): write plain Python and save it as .ale.` (general: no guide) or
`Language: Aleron, which is Python 3 with short forms of its own for machine learning. Learn them only from PY bench/ale.py guide ml.`
Sessions: `sheet, poker, changes, trains` and `tabular, full, vit, attn` (t115, t116); `holdout, tune, dropout, digits` (t117, t118).

## Ten tasks in one session (`ale` and `py`, runs t119 to t152)

As above with ten tasks, and these language lines. Two Python and two Aleron sessions ran at the same time.

- ML (`mlp, regression, cnn, textcls, ae, seqcls, reviews, semi, tabular, digits`):
  - Python: `Language: Python 3 with PyTorch (installed in PY).`
  - Aleron: `Language: Aleron, which is Python 3 with short forms of its own for machine learning. Learn them only from PY bench/ale.py guide ml.`
    The guide changed from run to run; each version is in the run's folder (`ml.md`).
  - Control, t147 and t148: Python: `Language: Python 3 with PyTorch (installed in PY). Write each program straight down and run pyflakes: it finds wrong names. Nothing needs working out beforehand.`
    (The guide of Aleron ends with such a sentence.)
  - t149 and t150: the same prompts as the control, with longer tasks: `full, vit, attn, holdout, tune, dropout, tabular, semi, reviews, digits`.
- General (t131 to t138: `logs, ledger, deps, maze, spans, grades, stock, vote, calc, life`, t133 and t134:
  `queue, wrap, sheet, poker, changes, trains, stock, spans, calc, life`; t141 to t146:
  `invoice, weblog, cache, markdown, sudoku, routes, interp, schema, diffcsv, agenda`):
  - Python: `Language: Python 3 (standard library).`
  - Aleron, t131 to t134: `Language: Aleron, which is Python 3 (standard library) that needs no imports: write plain Python and save it as .ale.`
  - Aleron, t135 to t144: `Language: Aleron, which is Python 3 (all of it, with the standard library) and needs no imports. Write the Python you would write anyway, straight down, and save it as .ale: check follows the types through the program and finds what would fail.`
  - Control, t143 to t146: Python: `Language: Python 3 (all of it, with the standard library). Write the Python you would write anyway, straight down, and save it as .py: pyflakes reads the program and finds names that are wrong.`
  - Aleron, t145 and t146: `Language: Aleron, which is Python 3 (all of it, with the standard library) and needs no imports. Write the Python you would write anyway, straight down, and save it as .ale: Aleron checks a program before it runs it: misspelt names, wrong types, wrong arguments and missing keys come back with their lines, so you need not look for those.`
    One command checked and ran; a program that the check stopped was not a submission (none was stopped).
  - t151 and t152, the tasks of t131 again: Python as in the control; Aleron: `Language: Aleron, which is Python 3 (all of it, with the standard library) and needs no imports. Write the Python you would write anyway, straight down, and save it as .ale: check reads the program and finds names that are wrong.`

A general-purpose agent that only answers "ok" costs 34,179 tokens: that much of every session is the agent's own
instructions.
