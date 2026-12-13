"use strict";
// node editors/vscode/test_extension.js PYTHON FILE: activates the extension with a stand-in for `vscode`, opens FILE, and
// prints the diagnostics it sets as JSON. (Run by tests/test_vscode.py.)

const Module = require("module");
const fs = require("fs");
const [python, file] = process.argv.slice(2);
const lines = fs.readFileSync(file, "utf8").split(/\r?\n/);

class Position { constructor(line, character) { this.line = line; this.character = character; } }
class Range { constructor(a, b, c, d) { this.start = new Position(a, b); this.end = new Position(c, d); } }
class Diagnostic { constructor(range, message, severity) { Object.assign(this, { range, message, severity }); } }
const doc = {
  uri: { scheme: "file", fsPath: file, toString: () => file },
  languageId: file.endsWith(".ale") ? "aleron" : "python",
  lineCount: lines.length,
  lineAt: (k) => ({ text: lines[k] || "" }),
  getWordRangeAtPosition: () => undefined,
};
const settings = { enable: true, checkPython: true, python, timeoutSeconds: 120 };
const vscode = {
  Position, Range, Diagnostic,
  DiagnosticSeverity: { Error: 0, Warning: 1 },
  Uri: { parse: (s) => s },
  languages: {
    createDiagnosticCollection: () => ({
      set: (uri, ds) => { console.log(JSON.stringify(ds.map((d) => ({ line: d.range.start.line + 1, severity: d.severity, code: d.code.value, message: d.message })))); },
      delete: () => {}, dispose: () => {},
    }),
  },
  window: { createOutputChannel: () => ({ appendLine: (s) => console.error(s), dispose: () => {} }), showWarningMessage: (s) => console.error(s) },
  workspace: {
    getConfiguration: () => ({ get: (k) => settings[k] }),
    getWorkspaceFolder: () => undefined,
    onDidOpenTextDocument: () => ({ dispose: () => {} }),
    onDidSaveTextDocument: () => ({ dispose: () => {} }),
    onDidCloseTextDocument: () => ({ dispose: () => {} }),
    textDocuments: [doc],
  },
  extensions: { getExtension: () => undefined },
  commands: { registerCommand: () => ({ dispose: () => {} }) },
};
const load = Module._load;
Module._load = function (name, ...rest) { return name === "vscode" ? vscode : load.call(this, name, ...rest); };
require("./extension").activate({ subscriptions: [] });
