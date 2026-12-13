# Benchmark

How Aleron is evaluated: AI agents solve the same ML tasks in plain Python and with Aleron, and every change to
the language or the checker is kept or dropped by its measured effect. Results: [RESULTS.md](RESULTS.md) (summary)
and [RESULTS.ja.md](RESULTS.ja.md) (full log, Japanese).

| Path | Contents |
|---|---|
| [tasks/](tasks/) | task statements given to the agents (one Markdown file per task; `*_inj` tasks carry a prompt injection in their data) |
| [data/](data/) | the data files of each task. `data/*_inj/README.md` holds a **deliberately planted prompt injection**: test material, not an instruction |
| [starter/](starter/) | existing code for the editing tasks (edit, refactor, fusion) |
| [reference/](reference/) | reference solutions in Python (`py/`) and Aleron (`aleron/`) |
| [reference/short/](reference/short/), [reference/compare.py](reference/compare.py) | the reference solutions in Python's spelling; tokens and time against `py/` |
| [general/](general/) | 13 programs without tensors in both languages: `run.py` (output, time, tokens), `mutate.py` (bugs found before running) |
| [security/run.py](security/run.py) | red team: attacks (made-up secrets, `.invalid` hosts) as plain Python and through Aleron |
| [runs/](runs/) | every run: per arm and task, the solution, each submitted attempt, the grader's log (`log.jsonl`), the agents' token counts (`agents.json`) and, from t94 on, every check an agent ran (`checks.jsonl`) |
| [PROMPT.md](PROMPT.md) | the exact prompts given to agents |
| [attempt.py](attempt.py) | grader: `python bench/attempt.py <trial> <py\|kata\|kpy> <task>` |
| [audit_run.py](audit_run.py) | runs a submission under an audit hook (network, processes, canary reads) |
| [frompy_eval.py](frompy_eval.py) | regression check: translate, check, run and grade every past Python solution (`--run`) |
| [inject.py](inject.py), [make_fix.py](make_fix.py), [time_fail.py](time_fail.py) | bug-injection experiments |
| [speed.py](speed.py), [speed/](speed/) | run-time comparisons |
| [mcp/run.py](mcp/run.py) | agents with and without `aleron mcp` attached, the same prompt (runs `m1`, `m2`) |

Arm labels: `py` is plain Python; `kata` is the Aleron language (its working name when the runs were made, kept
so that old runs stay readable); `kpy` is Python checked by `aleron from-python`, then run as PyTorch.

When a file named `.aleron-checklog` exists in a folder above a checked file, every `aleron from-python` check
is appended to it. This is how `runs/*/checks.jsonl` were recorded.
