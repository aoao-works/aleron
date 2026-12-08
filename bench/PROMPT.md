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
Do not read other files under bench/ (references, other runs), aileron/, examples/, tests/ or docs/.

Before submitting you may look at the data files and run `.venv/Scripts/python -m pyflakes <file>`
(static check) as often as you like. Do NOT run your program or any part of it: in this setting a
run is expensive, so the program must be right before it runs.

Submit with: .venv/Scripts/python bench/attempt.py {trial} py {task}
It runs your program in a fresh folder that contains the data files and grades the output. The first
submission is what counts; if it fails, fix it and submit again (at most 3 submissions in total).

End with a short report: number of submissions, final outcome, and anything that was unclear.
```

## Aileron (arm `kata`)

```
You are solving one benchmark task. Repository: <repo>
(use .venv/Scripts/python for every Python command).

Task: read bench/tasks/{task}.md.
Language: Aileron, a new language. Learn it only from `.venv/Scripts/python -m aileron guide`.
Write your solution to bench/runs/{trial}/kata/{task}/solution.kata (helper files, if any, in the same
folder). Create nothing outside that folder.
Do not read other files under bench/ (references, other runs), aileron/, examples/, tests/ or docs/.

Before submitting you may look at the data files and run `.venv/Scripts/python -m aileron check <file>`
(static check) as often as you like. Do NOT run your program or any part of it (no `aileron run`, no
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
Language: Python 3 with PyTorch, checked by Aileron. Learn the accepted subset only from
`.venv/Scripts/python -m aileron guide pytorch`.
Write your solution to bench/runs/{trial}/kpy/{task}/solution.py. Create nothing outside that folder
(the checker writes solution.ail next to it; ignore that file).
Do not read other files under bench/ (references, other runs), aileron/, examples/, tests/ or docs/.

Before submitting you may look at the data files and run `.venv/Scripts/python -m aileron from-python <file>`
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
`.venv/Scripts/python -m aileron from-python <file>`, reads your program without running it and reports
mistakes (shapes, dtypes, ML method) and anything it cannot read, each with a fix; make it print `ok`."
and no guide is named.

## Checked PyTorch, run as PyTorch (`kpy`, from run t102 on)

As "without the guide" above, but the submit paragraph is: "Submit with: .venv/Scripts/python bench/attempt.py
{trial} kpy {task}. It checks your program with the checker (an error stops the submission), then runs it with
Python in a fresh folder that contains the data files and grades the output." Aileron is the checker and PyTorch
the runtime: the program the agent wrote is the program that runs (before t102 the Aileron translation ran, with
its own random numbers; `bench/regrade_kpy.py` regrades earlier first submissions both ways).
