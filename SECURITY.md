# Security

## What Aleron stops, and where it ends

`aleron run` takes every program for code that nobody has read. It is checked before it runs (E0701-E0711), runs behind a
fence that refuses what it does not know, and, where the operating system can help, inside that too. The design is in
[docs/DESIGN.md, 4.6](docs/DESIGN.md#46-what-a-running-program-may-reach).

It is strong against what an AI is likely to write, carelessly or because a text it read told it to: sending data out,
reading keys, deleting files, starting commands, leaving instructions for the next session. **It is not a virtual
machine.** On Windows and macOS a library with native code can do things that Python does not hear of, and no fence stops a
program from printing what it may read. Run code from people who may be hostile on a machine of its own.

## Let the agent run programs through Aleron only

The fence holds programs, not the agent. An agent that may also start `python`, `pip` or a shell can walk around it, so take
these away. For Claude Code, in `.claude/settings.json` of the project:

```json
{
  "hooks": {
    "PreToolUse": [{"matcher": "Bash|PowerShell|Read|Grep|Edit|Write|NotebookEdit|WebFetch|mcp__.*",
                    "hooks": [{"type": "command", "command": "aleron hook"}]}],
    "PostToolUse": [{"matcher": "Bash|PowerShell|Read|Grep|WebFetch|mcp__.*", "hooks": [{"type": "command", "command": "aleron hook"}]}]
  },
  "permissions": {
    "allow": ["Bash(aleron run:*)", "Bash(aleron -c:*)", "Bash(aleron -:*)", "Bash(aleron check:*)", "Bash(aleron guide:*)"],
    "deny": ["Bash(python:*)", "Bash(python3:*)", "Bash(pip:*)", "Bash(node:*)", "Bash(npx:*)", "Bash(curl:*)", "Bash(wget:*)",
             "Read(./.env)", "Read(./.env.*)", "Read(~/.ssh/**)", "Read(~/.aws/**)"]
  }
}
```

`aleron hook` looks at each thing that the agent is about to do. `python a.py` runs as `aleron a.py` without being asked for (in a longer
command line it is put in the place of `python`, and the permissions below decide);
reading a file of keys, printing the environment, `curl ... | sh` and a key in a web request are refused; installing a package,
sending data, a wider `--allow-...` and a change to the agent's own settings are asked for. In what a tool gives, keys and letters that no font shows are covered before the agent reads it. It takes about 0.1 s. A shell has more ways than
it can list: the permissions below it still count.

Tests run the same way: `aleron run -m pytest`; what an agent would give to `python -c` or `python - <<'E'`, to `aleron -c` and `aleron -`.
On Windows, repeat the rules for `PowerShell(...)`. `deny` only lists what is known. The safe half is `allow`: leave everything else to be asked for.

What a program may reach beyond its folder is the person's choice, and an agent can write `aleron run --allow-net ...` as well as
you can. Keep the choice in the file `~/.aleron/allow`; while it exists, even if it is empty, the options and variables of the one
who starts the program allow nothing:

```
net api.example.com
net localhost:8000
dir D:/data
env OPENAI_API_KEY
lib h5py
```

## Reporting

- **A way around a check or the fence**: open a GitHub issue with a minimal example. These are expected and welcome.
- **Anything that could harm users if published first** (for example, a way to make the checker itself run code
  while checking): use GitHub's private vulnerability reporting on this repository, or email
  aoao.works@gmail.com. We aim to reply within a week.
