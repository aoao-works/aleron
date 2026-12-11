#!/usr/bin/env node
"use strict";
// Runs the Aleron checker, a Python program, at the version of this npm package.
//
// Aleron is run on code nobody has reviewed yet, so nothing in the current folder may be executed by accident:
// programs are looked up on PATH only (Windows would also try the current folder), Python runs with -P (a
// `json.py` in the folder is not imported), and uv ignores configuration files (they can name a package index).

const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const { version } = require("../package.json");
const windows = process.platform === "win32";

function find(name) {
  for (const dir of (process.env.PATH || "").split(path.delimiter)) {
    if (!path.isAbsolute(dir)) continue;
    const file = path.join(dir, windows ? name + ".exe" : name);
    try {
      fs.accessSync(file, fs.constants.X_OK);
      return file;
    } catch {}
  }
  return null;
}

// Is this Aleron version installed for this Python?
function installed(python) {
  const probe = "import importlib.metadata as m; print(m.version('aleron'))";
  const r = spawnSync(python, ["-P", "-c", probe], { encoding: "utf8", windowsHide: true });
  return r.status === 0 && r.stdout.trim() === version;
}

function command() {
  const run = ["-P", "-m", "aleron"];
  if (process.env.ALERON_PYTHON) return [process.env.ALERON_PYTHON, run];
  for (const name of ["python3", "python"]) {
    const python = find(name);
    if (python && installed(python)) return [python, run];
  }
  const uv = find("uv");
  if (uv) {
    const env = ["run", "--quiet", "--no-project", "--no-config", "--isolated", "--python", ">=3.11"];
    return [uv, [...env, "--with", `aleron==${version}`, "python", ...run]];
  }
  return null;
}

const found = command();
if (!found) {
  console.error(
    `aleron: this package runs the Aleron checker with Python, and found neither of these:\n` +
      `  uv                   https://docs.astral.sh/uv/  (recommended: it fetches the rest)\n` +
      `  aleron ${version} on Python 3.11 or newer:  pip install aleron==${version}\n` +
      `To use one particular Python, set ALERON_PYTHON to its path.`
  );
  process.exit(127);
}

const [program, args] = found;
process.on("SIGINT", () => {}); // Ctrl+C reaches Aleron too; let it decide the exit code
const result = spawnSync(program, [...args, ...process.argv.slice(2)], { stdio: "inherit" });
if (result.error) {
  console.error(`aleron: could not run ${program}: ${result.error.message}`);
  process.exit(127);
}
if (result.signal) process.kill(process.pid, result.signal);
process.exit(result.status ?? 1);
