"use strict";
// Aleron's findings in the editor: `python -m aleron check --json FILE` when an .ale or .py file is opened or saved.

const vscode = require("vscode");
const cp = require("child_process");
const path = require("path");
const { parse } = require("./findings");

const LANGUAGES = new Set(["aleron", "python"]);

/** @param {vscode.ExtensionContext} context */
function activate(context) {
  const found = vscode.languages.createDiagnosticCollection("aleron");
  const log = vscode.window.createOutputChannel("Aleron");
  const running = new Map();          // file -> the check that runs for it
  let told = false;                    // "Aleron is not installed" is said once

  const config = () => vscode.workspace.getConfiguration("aleron");

  async function python(doc) {
    const own = config().get("python");
    if (own) return own;
    try {                              // the interpreter chosen in the Python extension
      const ext = vscode.extensions.getExtension("ms-python.python");
      if (ext) {
        if (!ext.isActive) await ext.activate();
        const env = ext.exports && ext.exports.environments;
        const at = env && env.getActiveEnvironmentPath(doc.uri);
        if (at && at.path) return at.path;
      }
    } catch (e) {
      log.appendLine(`the Python extension gave no interpreter: ${e}`);
    }
    return process.platform === "win32" ? "python" : "python3";
  }

  function wanted(doc) {
    if (doc.uri.scheme !== "file" || !LANGUAGES.has(doc.languageId)) return false;
    if (doc.languageId === "python" && !config().get("checkPython")) return false;
    return config().get("enable");
  }

  async function check(doc) {
    if (!wanted(doc)) return;
    const file = doc.uri.fsPath;
    const before = running.get(file);
    if (before) before.kill();
    const folder = vscode.workspace.getWorkspaceFolder(doc.uri);
    const cwd = folder ? folder.uri.fsPath : path.dirname(file);
    const exe = await python(doc);
    const child = cp.execFile(exe, ["-m", "aleron", "check", "--json", file],
      { cwd, timeout: config().get("timeoutSeconds") * 1000, maxBuffer: 16 << 20, windowsHide: true },
      (error, stdout, stderr) => {
        if (running.get(file) !== child) return;          // a newer check took its place
        running.delete(file);
        const got = parse(stdout || "", file);
        if (got === null) {
          found.delete(doc.uri);
          log.appendLine(`${exe} -m aleron check --json ${file}: ${error ? error.message : ""}\n${stderr || stdout}`);
          if (!told && /No module named aleron|ENOENT|not recognized/i.test(`${stderr} ${error && error.message}`)) {
            told = true;
            vscode.window.showWarningMessage(
              `Aleron is not installed for ${exe}. Install it there (pip install "aleron[torch]"), or set "aleron.python".`);
          }
          return;
        }
        found.set(doc.uri, got.findings.map((f) => {
          const line = Math.min(f.line, Math.max(0, doc.lineCount - 1));
          const text = doc.lineAt(line).text;
          const col = Math.min(f.col, text.length);
          const word = doc.getWordRangeAtPosition(new vscode.Position(line, col));
          const range = word || new vscode.Range(line, col, line, Math.max(col + 1, text.length));
          const d = new vscode.Diagnostic(range, f.message,
            f.severity === "warning" ? vscode.DiagnosticSeverity.Warning : vscode.DiagnosticSeverity.Error);
          d.source = "aleron";
          d.code = { value: f.code, target: vscode.Uri.parse(`https://github.com/aoao-works/aleron/blob/main/docs/DESIGN.md#5-checks-error-codes`) };
          return d;
        }));
      });
    running.set(file, child);
  }

  context.subscriptions.push(
    found, log,
    vscode.workspace.onDidOpenTextDocument(check),
    vscode.workspace.onDidSaveTextDocument(check),
    vscode.workspace.onDidCloseTextDocument((doc) => found.delete(doc.uri)),
    vscode.commands.registerCommand("aleron.check", () => {
      const ed = vscode.window.activeTextEditor;
      if (ed) check(ed.document);
    }),
  );
  vscode.workspace.textDocuments.forEach(check);
}

function deactivate() {}

module.exports = { activate, deactivate };
