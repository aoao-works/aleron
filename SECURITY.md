# Security

## What the safety checks are, and are not

`aileron from-python` refuses programs that run code from text or files, start processes, reach hosts that are
not allowed, read secrets or the environment, touch files outside their folder, or hide what they call (codes
E0701-E0706). A refused program is never run, not even by the probe that learns its data's shapes.

These checks are **static and pattern-based**. They narrow what a program can do and make it visible before it
runs. **They are not a sandbox.** Run untrusted code in an isolated environment as well.

## Reporting

- **A way around a check** (a program that does one of the above without an E07xx error): open a GitHub issue with
  a minimal example. These are expected and welcome.
- **Anything that could harm users if published first** (for example, a way to make the checker itself run code
  while checking): use GitHub's private vulnerability reporting on this repository, or email
  aoao.works@gmail.com. We aim to reply within a week.
