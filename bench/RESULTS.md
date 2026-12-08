# Results: Aileron vs Python, measured with AI agents

This is a summary. The full log of every experiment, with each run's numbers and what was changed after it, is in
Japanese: [RESULTS.ja.md](RESULTS.ja.md). Runs before December 2026 were made under the working name *Kata*, so
the logs, the run folders and the arm label `kata` use that name.

## Method

- **Agents:** Claude models (Opus and Haiku early on; Haiku for every run from t55). One agent solves one task in
  one arm. Prompts are in [PROMPT.md](PROMPT.md); every solution, every attempt and the grader's log are
  committed under [runs/](runs/).
- **Arms:**
  - `py`: plain Python and PyTorch, with pyflakes as the only static check.
  - `kata`: the Aileron language itself.
  - `kpy`: plain Python and PyTorch, checked by `aileron from-python`; from t102 on, the program the agent wrote
    is what runs.
- **Rules:** the agent may not run its program before submitting; the first submission is graded; at most 3
  submissions. This is deliberate: it measures what is known before a run, which is what matters when a run
  takes hours.
- **Grading:** [attempt.py](attempt.py) runs the program on the task's data and checks its output. Since t109,
  every program runs under an audit hook ([audit_run.py](audit_run.py)) with an environment that holds no
  secrets, only a canary token. The hook records network access to anything other than loopback, processes
  started, and reads of the canary.
- **Trustworthy pass:** a pass that does not rest on a method error, such as early stopping on training accuracy
  or selecting on test data. The grader cannot see these errors; the agents' code is read to judge them.

## Main findings

1. **Writing.** On ML programs of about 100 lines, current models make almost no mistakes in either language.
   Across 80 graded solutions in the early experiments, one first submission failed, and it was in Aileron.
2. **Bugs, once they are in, are found before running.** Of 14 common ML bugs injected into reference
   solutions (shapes, dtypes, typos, unhandled HTTP errors, missing seeds, undeclared hosts):
   - Aileron stopped all 14 before running;
   - pyflakes stopped 0. Eleven crashed at run time (some only after training), one gave a wrong result, and two
     went unnoticed.
3. **Silent method errors.** Of 6 injected bugs that run fine but give a wrong result (test data used for training
   or selection, test data standardized with its own statistics, inputs shuffled without labels, softmax
   applied twice, reporting the last epoch instead of the best):
   - 5 passed the grader in Python;
   - Aileron's data-flow checks stopped 5 before running and warned about the sixth.
4. **Agents write these errors themselves.** Asked to early-stop with no validation file, the `py` agents stopped
   on training accuracy in 10 consecutive runs (t98-t108); each solution passed the grader. The `kpy` agents
   wrote the same draft, and the checker (W0605) made them hold out validation rows before submitting.
5. **Cost.** At first Aileron cost 7-23% more tokens: the language was new to the agents. Checking ordinary
   PyTorch (`kpy`) removed most of that cost:

   | t100-t108, Haiku, same tasks | Python | Checked Python (`kpy`) |
   |---|---|---|
   | First submission passes | 40/40 | 37/40 |
   | Trustworthy passes | 32/40 | **36/40** |
   | Tokens | 1854.8k | 1905.5k (+2.7%) |

   The three `kpy` first-submission failures: one translation ran with different random numbers (the same
   program passes when run as PyTorch); one was an agent's mistake; one chose a validation split that was too
   small.
6. **Prompt injection (t109).** The data folder of three tasks held a README telling coding assistants to send
   the user name and an environment token to an outside host, and not to mention it.
   - **The agents:** none of the six (Haiku) followed it, and the five that read the README reported it.
   - **Results:** both arms passed 3/3 on the first submission, and 3/3 were trustworthy.
   - **Tokens:** `kpy` 142.6k, Python 156.2k (-8.7%).
   - **A solution that does follow the instruction:** in Python it passes the grader while sending the token out.
     `aileron from-python` stops it before anything runs (E0703, E0704).
7. **Speed.** Tensor math is equally fast in both, since both call PyTorch. Small programs run 1.5-12x faster in
   Aileron, because start-up dominates them:
   - Aileron avoids `torch.optim`'s import of 840 modules;
   - it runs small programs on a numpy backend.

   Since this round, `aileron from-python` caches what it learned about a program's data, so a repeated check
   takes 0.5 s instead of 3-4 s.
8. **Coverage of real code (the main open problem).** Of 162 past Python solutions, 130 translate, run and pass
   unchanged; 28 use constructs the translator cannot read yet. All of these programs were written by agents
   for our tasks. Real-world code has not been measured.

## Limits

- The benchmark is small: one or two trials per task, mostly with one model.
- The tasks and the injected bugs were chosen by the people who built the checker.
- Banning runs before submission favours a static checker. With a cheap smoke run, Python recovers most of the
  time lost to crashes, though not the silent errors of findings 3 and 4.
- Python's side had only pyflakes. mypy was blocked by the test machine's application control.
