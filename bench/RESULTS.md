# Results: Aleron vs Python, measured with AI agents

This is a summary. The full log of every experiment, with each run's numbers and what was changed after it, is in
Japanese: [RESULTS.ja.md](RESULTS.ja.md). Runs before December 2026 were made under the working name *Kata*, so
the logs, the run folders and the arm label `kata` use that name.

## Method

- **Agents:** Claude models (Opus and Haiku early on; Haiku for every run from t55). One agent solves one task in
  one arm. Prompts are in [PROMPT.md](PROMPT.md); every solution, every attempt and the grader's log are
  committed under [runs/](runs/).
- **Arms:**
  - `py`: plain Python and PyTorch, with pyflakes as the only static check.
  - `kata`: the Aleron language itself.
  - `kpy`: plain Python and PyTorch, checked by `aleron from-python`; from t102 on, the program the agent wrote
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
   Across 80 graded solutions in the early experiments, one first submission failed, and it was in Aleron.
2. **Bugs, once they are in, are found before running.** Of 14 common ML bugs injected into reference
   solutions (shapes, dtypes, typos, unhandled HTTP errors, missing seeds, undeclared hosts):
   - Aleron stopped all 14 before running;
   - pyflakes stopped 0. Eleven crashed at run time (some only after training), one gave a wrong result, and two
     went unnoticed.
3. **Silent method errors.** Of 6 injected bugs that run fine but give a wrong result (test data used for training
   or selection, test data standardized with its own statistics, inputs shuffled without labels, softmax
   applied twice, reporting the last epoch instead of the best):
   - 5 passed the grader in Python;
   - Aleron's data-flow checks stopped 5 before running and warned about the sixth.
4. **Agents write these errors themselves.** Asked to early-stop with no validation file, the `py` agents stopped
   on training accuracy in 10 consecutive runs (t98-t108); each solution passed the grader. The `kpy` agents
   wrote the same draft, and the checker (W0605) made them hold out validation rows before submitting.
5. **Cost.** At first Aleron cost 7-23% more tokens: the language was new to the agents. Checking ordinary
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
     `aleron from-python` stops it before anything runs (E0703, E0704).
7. **Speed.** Tensor math is equally fast in both, since both call PyTorch. Small programs run 1.5-12x faster in
   Aleron, because start-up dominates them:
   - Aleron avoids `torch.optim`'s import of 840 modules;
   - it runs small programs on a numpy backend.

   Since this round, `aleron from-python` caches what it learned about a program's data, so a repeated check
   takes 0.5 s instead of 3-4 s.
8. **Coverage of real code (the main open problem).** Of 162 past Python solutions, 130 translate, run and pass
   unchanged; 28 use constructs the translator cannot read yet. All of these programs were written by agents
   for our tasks. Real-world code has not been measured.

9. **The Aleron language against Python, Haiku, four tasks in one session (t113-t118).** Total tokens of a session:

   | Runs | Python | Aleron | Difference |
   |---|---|---|---|
   | general, t113-t114 (two-page guide) | 120,322 | 126,646 | +5.3% |
   | general, t115-t116 (no guide: "write plain Python") | 130,492 | 149,894 | +14.9% |
   | ML, t113-t114 | 112,662 | 123,258 | +9.4% |
   | ML, t115-t116 | 127,316 | 123,800 | -2.8% |
   | ML, t117-t118 | 113,932 | 111,999 | -1.7% |

   No difference is established: two sessions of the same arm differ by up to 30% (Python ML: 54,996 and 72,320),
   and most of a session is the agent's fixed instructions. In t115-t118:
   - **First submissions that pass:** Aleron 24 of 24, Python 23 of 24.
   - **Size of the ML programs:** 14,761 characters in Aleron, 32,097 in Python (-54%).
   - **Time to run the ML programs:** 31 s in Aleron, 110 s in Python. The data is small, so importing PyTorch is
     a large part of it.

10. **Ten tasks in one session (t119-t152).** An agent that does nothing already costs 34,179 tokens, so ten tasks
    share that cost. Total tokens of two sessions:

    | Runs | Python | Aleron | Difference |
    |---|---|---|---|
    | ML, t119-t120 | 124,880 | 139,328 | +11.6% |
    | ML, t121-t122 | 134,282 | 145,332 | +8.2% |
    | ML, t123-t124 | 129,899 | 138,132 | +6.3% |
    | ML, t129-t130 (shorter guide) | 131,380 | 124,783 | -5.0% |
    | **ML, t147-t148, the same wording for both** | 134,399 | 122,638 | **-8.7%** |
    | **ML, t149-t150, longer tasks, the same wording** | 148,468 | 140,566 | **-5.3%** |
    | general, t131-t132 | 191,091 | 179,282 | -6.2% |
    | general, t133-t134 | 183,745 | 199,014 | +8.3% |
    | general, t135-t136 | 188,472 | 174,853 | -7.2% |
    | general, t137-t138 | 173,584 | 167,179 | -3.7% |
    | general, t141-t142 (new tasks) | 257,944 | 223,255 | -13.4% |
    | **general, t143-t144, the same wording for both** | 244,713 | 258,780 | **+5.7%** |
    | general, t145-t146 (Aleron told what its check finds) | 227,205 | 309,754 | +36% |
    | **general, t151-t152, the same wording for both** | 174,041 | 171,491 | **-1.5%** |

    - **Machine learning:** Aleron costs 5 to 9% less. Each Aleron session of t147 to t150 is below the Python session
      beside it, and all 80 first submissions pass. The programs are about half as long (t149 and t150: 22,100 characters
      against 42,100) and ran in 82 s instead of 308 s.
    - **General programs:** no advantage. A general `.ale` program is Python, and the differences follow the wording of
      the prompt: "write it straight down" saved more than the language did, and gave its saving to Python too in the
      two controls (+5.7% and -1.5%). Telling the agent what the check finds made it spend a third more.
    - **Method errors:** one Python solution stopped early on training accuracy and passed the grader (t150,
      `holdout`). Both Aleron sessions had written the same, and the check (W0605) made them hold out rows.
    - t139 and t140 are left out: the benchmark's own runner was broken.

11. **Any Python program: `aleron run x.py`.** It checks the program, runs it behind the fence, and runs long loops as
    JavaScript on Node.js. Of 168 past Python solutions of general tasks, 167 print exactly what Python prints, and one
    is refused because it calls `eval`.

    | Total of the 168 | Seconds |
    |---|---|
    | `python x.py` | 73.3 |
    | `aleron run x.py`, first time, check included | 48.6 |
    | `aleron run x.py`, later | 29.7 |

    A short program is slower the first time (about 0.2 s against 0.1 s, with two running at once), and equal afterwards.
    Mistakes put into these programs at random, found before running (no finding in 1030 past programs is false;
    one is a refusal of `eval`):

    | | Mistakes | Aleron | pyflakes |
    |---|---|---|---|
    | 13 short programs ([mutate.py](general/mutate.py)) | 210 and 215 | 67% | 26% |
    | solutions of agents for general tasks | 533 | 56% | 28% |
    | solutions of t141 to t146, none of them used to build the rules at first | 256 | 54% | 27% |
    | solutions of agents for ML tasks | 242 | 85% | 29% |

    Of the mistakes that crash, Aleron finds 80 to 85%. What it misses is mostly not a wrong use of a value but
    a wrong value: `<` for `<=`, or one too many.

12. **False alarms on code by others.** The check of Python reported 178 problems in the 693 files of Python's standard
    library, nearly all of them false: code that agents do not write, such as parts of classes that other classes
    complete, or branches that end in a function that never returns. It reports 6 now, two of them correct. In libraries it still reports more than that, some of them real: SymPy calls a function
    without an argument it needs.

13. **The fence, attacked again.** Of about sixty new attempts to get around it, more than a dozen worked; the main ones
    are part of [security/run.py](security/run.py) now. A program could replace `os.path.normcase` with its own function, reach
    the fence's own list through `gc`, or read a file in the moment another thread was being looked at; SQLite's
    `attach` and `file:` URLs wrote outside the folder; asyncio on Windows connected to an address given as a number;
    Tcl (`tkinter`) started programs. All are stopped, and windows (`tkinter`, `turtle`) are refused with them.

14. **Default deny, and the system behind it (December 2026).** The fence listed what it refuses; now it refuses what it does not
    know, and on Linux Landlock and seccomp, on Windows a rule of the process, stand behind it. About 150 more attempts were
    made. What worked before: leaving code or instructions for the next program, or the next AI session (`CLAUDE.md`,
    `pyproject.toml`, `.pyc`, a module of the working folder); native code of libraries (`h5py`); frames and code objects reached by way
    of exceptions; and the cache of Aleron itself, in a program that runs in the home folder; and the fence's own
    functions, whose closures a program could rewrite once it had `getattr` under another name (`g = getattr`); a short name of Windows (`ENV~1` for `.env`) on the
    JavaScript engine; a thread that changes the folder between the look at `../x` and its opening; and any proxy that listens
    on this machine. And an AI that starts a program could
    have allowed it a host with an option: `~/.aleron/allow` takes that from it. A later round found five more and closed each:
    a `__del__` that writes after Python has taken the audit hook down (the end of a run is now inside the fence); a garbage
    collection that interrupts the fence's own work and reaches its tables; three ways into SQLite (a connection without the
    limit, the limit removed, a connection made through a subclass); `sys.monitoring` and a second audit hook, which could see
    what the fence calls; and a program that swaps a standard-library helper (`time.strftime`) the fence relied on.
    [security/run.py](security/run.py) has 75 attacks in Python now (the five escapes of the later round are tests in tests/test_guard.py); over 988 past solutions nothing was refused wrongly. Native code of libraries is refused by default as well, but for
    a list of those that do nothing unseen; 33 typical programs with pandas, scikit-learn, Matplotlib, XGBoost, FastAPI and the like run as
    they do in Python, but for Polars, which is not on it.

15. **JavaScript against Python, at random.** Programs put together at random ran in both ways. Of the first 600, 3 printed something
    else in JavaScript; the causes, and others found beside them, are repaired: the order in which parts of a statement are computed
    (`x in f()`, `a[f()] = g()`, `d.get(k, f())`), a value computed twice, the variable of a comprehension that has the name of an
    outer one, the last digit of `math.hypot`, `0 / -5`. Of 12,000 after that, none differs. Two harder generators (side effects,
    closures, inheritance and shared iterators; every function of text, numbers and lists) found about 30 more causes: 0 of the last
    10,000 programs that ran as JavaScript differ.

16. **What an AI reads.** Diagnostics are one line each, an uncaught error three lines, a syntax error one line. Over the past checks that found
    something, 30% fewer tokens.

17. **Well-known silent mistakes in ordinary PyTorch code (bench/silent).** A plain training script (an MLP with Dropout,
    `CrossEntropyLoss`, clipping, an accuracy at the end) and 17 mistakes that are well known in PyTorch code, each one
    line changed: no `zero_grad`, `total += loss`, softmax or argmax over the batch, `F.dropout` without
    `training=self.training`, clipping after the step, `.eval()` left on after the first step, labels shuffled apart
    from inputs, and so on. Twelve of them run to the end and print a plausible number. `aleron check` reports all 17
    before the program runs, with no finding on the script itself; pyflakes 4.1 reports none of them. The mistakes were
    chosen by the people who built the checker, and the checks were written to find them: this measures coverage of
    known mistakes, not of new ones. `python bench/silent/run.py`

18. **Aleron as an MCP server, not named in the prompt (m1, m2, December 2026).** `aleron mcp` gives an agent two tools,
    `check` and `explain`. Two arms got the same prompt and tools (Read, Edit, Write, Glob, Grep, pyflakes; no running the
    program). The `mcp` arm also had the server attached, and its prompt did not mention it. This is the setting of
    somebody who adds the server and goes on asking as before. Each agent was Claude Code (`claude -p --restricted`,
    Haiku 5.5) in a fresh folder outside the repository ([mcp/run.py](mcp/run.py)).

    | | without | with the MCP server |
    |---|---|---|
    | Agents that called `check` without being told to | — | **46 of 46** |
    | **holdout ×10** (write from nothing; early stopping, no validation file): early-stopped on training accuracy | **4 of 10** | **0 of 10** |
    | holdout: pass the grader | 10 of 10 | 10 of 10 |
    | holdout: tokens / time of the 10 agents | 458k / 145 s | 570k (+24%) / 230 s |
    | **review ×2** (17 one-line mistakes of bench/silent + a clean copy, "review before the long run"): fixed | 34 of 34 | 34 of 34 |
    | review: tokens / time of the 36 agents | 1,103k / 280 s | 1,393k (+26%) / 619 s |

    - **Where it helps: a method error the agent writes itself, unasked.** Four Python solutions picked the best epoch on
      training accuracy and passed the grader. The comments of all four say so ("No validation file is given, so the monitored
      accuracy is the training accuracy"). Two of the ten `mcp` drafts did the same; the agents' own call to `check` gave
      W0605, and both held out rows before finishing. With 10 runs per arm the difference is not established (Fisher, two-sided
      p ≈ 0.09).
    - **Where it does not: bugs the agent is asked to look for.** Told to review a 43-line script, Haiku 5.5 fixed every one of
      the 17 mistakes by reading, with or without the server. Every agent also made the same harmless extra change in both arms,
      printing the mean loss in place of the sum, including in the clean copy. Here the server only cost 26% more tokens and
      twice the time.
    - **A miss of Aleron found on the way.** One of the four (holdout-10) reads its files with `os.path.join(HERE, name)`. The
      translation stops there, so the data-flow checks do not run, and `aleron check` printed `ok`, with nothing to say that
      some checks were skipped. With that one call removed, W0605 is reported. Both are fixed now: `os.path.join(HERE, name)` is
      translated, so this solution gets W0605; and when a program cannot be translated, `check` says which line stopped it and
      that the W06xx checks did not run, before its `ok` (`--json`: `untranslated`; `--github`: a notice).

## Limits

- The benchmark is small: one or two trials per task, mostly with one model.
- The tasks and the injected bugs were chosen by the people who built the checker.
- Banning runs before submission favours a static checker. With a cheap smoke run, Python recovers most of the
  time lost to crashes, though not the silent errors of findings 3 and 4.
- Python's side had only pyflakes. mypy was blocked by the test machine's application control.
