"use strict";
// What `aleron check --json FILE` printed, as plain objects for the editor (no `vscode` here, so it can be tested alone).

const path = require("path");

/**
 * @param {string} text   the output of `aleron check --json FILE`
 * @param {string} file   the file that was checked
 * @returns {{ok: boolean, findings: Array<{line: number, col: number, severity: string, code: string, message: string}>}|null}
 *          null when the output is not what Aleron prints (Aleron missing, a crash)
 */
function parse(text, file) {
  const start = text.indexOf("{");
  if (start < 0) return null;
  let got;
  try {
    got = JSON.parse(text.slice(start));
  } catch (e) {
    return null;
  }
  if (!got || !Array.isArray(got.diagnostics)) return null;
  const same = (f) => !f || path.basename(f) === path.basename(file);
  const findings = got.diagnostics
    .filter((d) => same(d.file))
    .map((d) => {
      let message = d.msg;
      if (d.expected !== undefined && !message.includes(` ${d.expected}`)) message += `\nexpected: ${d.expected}`;
      if (d.got !== undefined && !message.includes(` ${d.got}`)) message += `\ngot: ${d.got}`;
      if (d.fix) message += `\nfix: ${d.fix}`;
      return {
        line: Math.max(0, (d.line || 1) - 1),
        col: Math.max(0, (d.col || 1) - 1),
        severity: d.severity === "warning" ? "warning" : "error",
        code: d.code,
        message,
      };
    });
  return { ok: !!got.ok, findings };
}

module.exports = { parse };
