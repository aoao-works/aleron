# Why Aleron exists

[日本語](ja/STORY.md)

Less and less code is typed by hand. More and more of it is written by AI agents, and that is becoming the normal
way to build software.

Every widely used programming language was designed for people: to be read, written, taught and debugged by
humans. Aleron starts from a question: **if AI does the reading and the writing, do we still need a language
designed for humans?** Or do we need one designed for AI: cheap in tokens, checked before it runs, fast to run,
and hard to turn against the people who use it?

I built Aleron to rethink, from the beginning, how we write software now that AI agents write it. This page
explains where the project comes from, what I have learned so far, and what I would like to hear from you. The
technical case, with measurements, is in [VISION.md](VISION.md).

## Four problems

Aleron sets out to solve four problems in the code AI writes.

1. **Tokens.** Every token an agent reads or writes costs time and money. The language should let an agent say
   what it means in as few tokens as possible.
2. **Errors before running.** An agent should learn that its program is wrong before running it: not after an
   hour of training, and not never. Many mistakes in ML code produce no error at all. The program finishes and
   prints a number that cannot be trusted.
3. **Speed.** Agents run small programs again and again. Those programs should start and finish as fast as
   possible.
4. **Attacks and leaks.** An agent can be steered by text it reads: a README in a dataset, a web page, an issue.
   A program should not be able to send secrets out, start processes or reach the network without declaring it,
   and that should be checked before anything runs.

## Not designed for human convenience

Aleron is written by AI and read by AI. It has no features whose only purpose is to make code pleasant for people
to read or write. Where human convenience and the needs of an AI agent differ, the agent wins.

This does not take people out of the loop. It changes their role. A person no longer needs to read every line,
but they do need to know what a program can and cannot do before it runs: which data it trained on, which hosts
it can reach, and whether its reported score means anything. Aleron's job is to make those facts checkable, so
that people can trust code they did not read.

## What I have learned so far

I built the language and then measured it. AI agents solve the same tasks in plain Python and with Aleron, and
every prompt, solution and log is committed. Some of my starting assumptions held. One did not, yet.

- **Tokens: the assumption did not hold, yet.** When agents wrote Aleron directly, they spent 7-23% more tokens
  than in Python. Today's models have read a vast amount of Python and none of Aleron, and that outweighed a
  shorter syntax. So Aleron now also checks the PyTorch that agents already write (`aleron from-python`), which
  costs 2.7% more tokens than plain Python. Fewer tokens per program is not enough on its own: the model also
  has to know the language.
- **Errors before running: the clearest result.** Of 14 common bugs injected into working programs, Aleron
  stopped all 14 before running; pyflakes stopped none. Of 6 bugs that run fine but give a wrong result, 5 passed
  the grader in Python; Aleron stopped 5 and warned about the sixth. Agents also write such bugs on their own:
  asked to early-stop without a validation file, the Python agents stopped on training accuracy in 10 runs out
  of 10, and every one of those programs passed the grader.
- **Speed: faster where the time goes.** Tensor math is equally fast either way, because both call PyTorch. Small
  programs run 1.5-12x faster in Aleron, because most of their time is start-up.
- **Attacks and leaks: stopped before running.** I planted a README in a dataset telling coding assistants to send
  a token to an outside host. A program that follows it passes the grader in Python while sending the token out;
  Aleron stops it before anything runs. This is not a sandbox, and it blocks known patterns. Ways around it are
  welcome.

The benchmark is small, I chose its tasks, and real-world code has not been measured.
[bench/RESULTS.md](../bench/RESULTS.md) has the details, including where Aleron does not help.

The plan follows TypeScript's path: check the Python that agents already write, turn those checks into language
features, and arrive at a language in which the guarantees hold by construction. The core of that language is
already in this repository.

## The name

*Alerón* is Spanish for aileron, from the Latin *ala*, wing. An aileron is a small surface at the edge of a wing.
It is small, but moving it turns the whole aircraft. Aleron is meant to be that kind of change: a small language
that turns how we think about building software, now that AI writes it.

The name also reads as an acronym: **AI Language for Efficient, Reliable, Optimized Networks.** Efficient in
tokens, reliable because it is checked before it runs and cannot quietly reach outside, optimized to run fast:
the four problems above, for the neural networks that AI agents now build.

## Tell me what you think

This project rests on a bet, and I would rather hear now than later that it is wrong. I would especially like to
hear:

1. **Does code still need to be readable by people?** If AI writes and reads it, where must a person still read
   code, and what could replace that reading?
2. **A new language, or checks on the ones models already know?** My data says agents spend fewer tokens in a
   language they already know. Is a new AI-first language worth that cost, and how would you close the gap?
3. **Which of the four problems matters most to you, and what is missing from the list?**
4. **Have you seen AI-written code that was silently wrong, or that did something it should not have?** Concrete
   examples help most.

Please join the conversation in [GitHub Discussions](https://github.com/aoao-works/aleron/discussions). Bugs and
wrong diagnostics are welcome as [issues](https://github.com/aoao-works/aleron/issues); see
[CONTRIBUTING.md](../CONTRIBUTING.md).
