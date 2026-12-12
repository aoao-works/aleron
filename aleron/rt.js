// Runtime of the JavaScript code generator (jsgen.py): the same results as runtime.py, value for value.
// Int: a JS number while it is a safe integer, otherwise a BigInt (never a BigInt that fits in a safe integer,
// so `===` compares any two Ints). Str: a JS string; `wide` is set once a character above U+FFFF can be present,
// and the string functions then count characters, not UTF-16 units. List, tuple: Array. Dict: Map.
"use strict";
const fs = require("fs");
const MAX = Number.MAX_SAFE_INTEGER;
let wide = false;
let compensated = true;              // sum() of floats: Python's before 3.12 just adds (launch.runtime)

class AleError extends Error {
  constructor(kind, msg) { super(msg); this.kind = kind; }
}
const fail = (kind, msg) => { throw new AleError(kind, msg); };

class Ok { constructor(value) { this.value = value; } }
class Err { constructor(error) { this.error = error; } }
class Failed extends Error { constructor(error) { super(show(error, "Str")); this.kind = "Failed"; this.error = error; } }
const need = (r) => { if (r instanceof Err) throw new Failed(r.error); return r.value; };
class Variant { constructor(tag, vals) { this.tag = tag; this.vals = vals; } }
class Struct {}

// ---- Int
const norm = (b) => (b <= 9007199254740991n && b >= -9007199254740991n ? Number(b) : b);
const bigAdd = (a, b) => norm(BigInt(a) + BigInt(b));
const bigSub = (a, b) => norm(BigInt(a) - BigInt(b));
const bigMul = (a, b) => norm(BigInt(a) * BigInt(b));
const small = (a, b) => typeof a === "number" && typeof b === "number" && (a | 0) === a && (b | 0) === b;
const bitAnd = (a, b) => small(a, b) ? a & b : norm(BigInt(a) & BigInt(b));
const bitOr = (a, b) => small(a, b) ? a | b : norm(BigInt(a) | BigInt(b));
const bitXor = (a, b) => small(a, b) ? a ^ b : norm(BigInt(a) ^ BigInt(b));
function shl(a, b) { if (b < 0) fail("ValueError", "negative shift count"); return norm(BigInt(a) << BigInt(b)); }
function shr(a, b) {
  if (b < 0) fail("ValueError", "negative shift count");
  return small(a, b) ? (b > 31 ? (a < 0 ? -1 : 0) : a >> b) : norm(BigInt(a) >> BigInt(b));
}
function zero() { fail("ZeroDivisionError", "division by zero"); }
function bigDiv(a, b) {
  a = BigInt(a); b = BigInt(b);
  if (b === 0n) zero();
  const q = a / b;
  return norm(a % b !== 0n && (a < 0n) !== (b < 0n) ? q - 1n : q);
}
function bigMod(a, b) {
  a = BigInt(a); b = BigInt(b);
  if (b === 0n) zero();
  const r = a % b;
  return norm(r !== 0n && (r < 0n) !== (b < 0n) ? r + b : r);
}
function ipow(a, b) {
  if (b < 0) fail("ValueError", `${a} ** ${b}: an Int power needs an exponent >= 0`);
  const r = typeof a === "number" ? a ** Number(b) : NaN;
  return Number.isSafeInteger(r) ? r : norm(BigInt(a) ** BigInt(b));
}
function iabs(x) { return x < 0 ? -x : x; }
function range(x) {
  if (typeof x !== "number" || x > 70368744177664 || x < -70368744177664) fail("OverflowError", `range bound ${x} is too large`);
  return x;
}
function step(x) {
  if (x === 0) fail("ValueError", "range() arg 3 must not be zero");
  return range(x);
}
function toInt(x) {
  if (Number.isNaN(x)) fail("ValueError", "cannot convert float NaN to integer");
  if (!Number.isFinite(x)) fail("OverflowError", "cannot convert float infinity to integer");
  x = Math.trunc(x);
  return Number.isSafeInteger(x) ? x : norm(BigInt(x));
}
const ifloor = (x) => toInt(Math.floor(x)), iceil = (x) => toInt(Math.ceil(x));
const toFloat = (x) => Number(x) + 0;             // + 0: the Int zero has no sign

// ---- Float
const fdz = (b) => (b === 0 ? zero() : b);        // used as a / (b || fdz(b))
function fmod(a, b) {
  if (b === 0) zero();
  const r = a % b;
  return r !== 0 ? ((r < 0) !== (b < 0) ? r + b : r) : (b < 0 || Object.is(b, -0) ? -0 : 0);
}
function fpow(a, b) {
  a = Number(a); b = Number(b);
  if (a === 0 && b < 0) fail("ZeroDivisionError", "zero to a negative power");
  if (a < 0 && Number.isFinite(b) && !Number.isInteger(b)) fail("ValueError", "a negative Float to a fractional power");
  const r = b === 0 || a === 1 ? 1 : a ** b;
  if (!Number.isFinite(r) && Number.isFinite(a) && Number.isFinite(b)) fail("OverflowError", "Float power is too large");
  return r;
}
function sqrt(x) { return x < 0 ? fail("ValueError", "expected a nonnegative input") : Math.sqrt(x); }
function log(x) { return x <= 0 ? fail("ValueError", "expected a positive input") : Math.log(x); }
function exp(x) { return x > 709.782712893384 && x !== Infinity ? fail("OverflowError", "math range error") : Math.exp(x); }
function trig(f, x) { return Number.isFinite(x) || Number.isNaN(x) ? f(x) : fail("ValueError", "expected a finite input"); }
function round(x) {
  if (!Number.isFinite(x)) toInt(x);
  const r = Math.round(x);
  return (Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r) + 0;
}

// ---- text
const wideIn = (s) => { if (!wide && /[\ud800-\udbff]/.test(s)) wide = true; return s; };
const chars = (s) => Array.from(s);
function strLen(s) { return wide ? chars(s).length : s.length; }
function strAt(s, i) {
  if (!wide && i >= 0 && i < s.length) return s[i];
  const c = chars(s), n = c.length;
  return c[i < 0 ? n + i : i] ?? fail("IndexError", "string index out of range");
}
function strSlice(s, a, b) { return wide ? chars(s).slice(a, b).join("") : s.slice(a, b); }
function strClamp(s, a, b) { return strSlice(s, Math.max(0, a), Math.max(0, a, b)); }
function strRev(s) { return chars(s).reverse().join(""); }
function strRep(s, n) { return n > 0 ? s.repeat(n) : ""; }
function strCmp(a, b) {
  if (!wide) return a < b ? -1 : a > b ? 1 : 0;
  const x = chars(a), y = chars(b);
  for (let i = 0; i < x.length && i < y.length; i++) if (x[i] !== y[i]) return x[i].codePointAt(0) - y[i].codePointAt(0);
  return x.length - y.length;
}
function strFind(s, sub) {
  const i = s.indexOf(sub);
  return wide && i > 0 ? chars(s.slice(0, i)).length : i;
}
const SPACE = "[\\t-\\r\\x1c- \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]";
const TRIM = new RegExp(`^${SPACE}+|${SPACE}+$`, "g"), WORDS = new RegExp(`${SPACE}+`);
const strTrim = (s) => s.replace(TRIM, "");
function strSplit(s, sep) {
  if (sep !== "") return s.split(sep);
  s = strTrim(s);
  return s === "" ? [] : s.split(WORDS);
}
const strReplace = (s, a, b) => (a === "" ? s : s.split(a).join(b));
function strLines(s) {
  const out = s.split(/\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]/);
  if (out[out.length - 1] === "") out.pop();
  return out;
}
const strIsDigit = (s) => /^[0-9]+$/.test(s), strIsAlpha = (s) => /^\p{L}+$/u.test(s);
function ord(s) { return strLen(s) === 1 ? s.codePointAt(0) : fail("ValueError", `ord needs one character, got ${pyRepr(s)}`); }
function chr(n) {
  if (!(n >= 0 && n <= 0x10ffff)) fail("ValueError", "chr() arg not in range(0x110000)");
  if (n > 0xffff) wide = true;
  return String.fromCodePoint(n);
}
function parseInt_(s) {
  const t = strTrim(s).replace(/(?<=[0-9])_(?=[0-9])/g, "");
  if (!/^[+-]?[0-9]+$/.test(t)) return new Err(`not an integer: ${pyRepr(s)}`);
  const v = Number(t);
  return new Ok(Number.isSafeInteger(v) ? v + 0 : norm(BigInt(t.replace("+", "").replace(/^-/, "")) * (t[0] === "-" ? -1n : 1n)));
}
function parseFloat_(s) {
  const t = strTrim(s).replace(/(?<=[0-9])_(?=[0-9])/g, "");
  if (/^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$/.test(t)) return new Ok(Number(t));
  const m = /^([+-]?)(inf|infinity|nan)$/i.exec(t);
  if (!m) return new Err(`not a number: ${pyRepr(s)}`);
  return new Ok(m[2].toLowerCase() === "nan" ? NaN : m[1] === "-" ? -Infinity : Infinity);
}
function pyRepr(s) {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'";
  let out = q;
  for (const c of s) {
    if (c === q || c === "\\") out += "\\" + c;
    else if (c === "\n") out += "\\n";
    else if (c === "\r") out += "\\r";
    else if (c === "\t") out += "\\t";
    else if (c < " " || c === "\x7f") out += "\\x" + c.charCodeAt(0).toString(16).padStart(2, "0");
    else out += c;
  }
  return out + q;
}

// ---- numbers as text: JS rounds an exact tie away from zero, Python to the even digit
function sci(x, p) {                  // x > 0 -> [p digits, exponent], rounded half to even
  const k = Math.min(100, p + 24);
  const full = x.toExponential(k), at = full.indexOf("e");
  let digits = full[0] + full.slice(2, at), e = Number(full.slice(at + 1));
  const rest = digits.slice(p);
  let head = digits.slice(0, p);
  if (rest[0] > "5" || (rest[0] === "5" && (/[1-9]/.test(rest.slice(1)) || Number(head[p - 1]) % 2 === 1))) {
    head = String(BigInt(head) + 1n);
    if (head.length > p) { head = head.slice(0, p); e++; }
  }
  return [head, e];
}
const special = (x) => (Number.isNaN(x) ? "nan" : x < 0 ? "-inf" : "inf");
const exp2 = (e) => (e < 0 ? "-" : "+") + String(Math.abs(e)).padStart(2, "0");
function g(x) {                       // "%.6g"
  if (Number.isInteger(x) && x < 1000000 && x > -1000000) return Object.is(x, -0) ? "-0" : String(x);
  if (!Number.isFinite(x)) return special(x);
  const sign = x < 0 ? "-" : "";
  const [d, e] = sci(Math.abs(x), 6);
  let s;
  if (e < -4 || e >= 6) {
    const t = d.slice(1).replace(/0+$/, "");
    s = d[0] + (t ? "." + t : "") + "e" + exp2(e);
  } else if (e < 0) s = ("0." + "0".repeat(-e - 1) + d).replace(/0+$/, "");
  else {
    const t = d.slice(e + 1).replace(/0+$/, "");
    s = d.slice(0, e + 1) + (t ? "." + t : "");
  }
  return sign + s;
}
const TENS = [1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15];
function between(x, n) {              // x * 10**n, if that is small and nowhere near a half: rounding it is easy. Else -1
  const y = n < 16 && n >= 0 ? Math.abs(x) * TENS[n] : 1e9;
  if (!(y < 1e9)) return -1;
  const f = y - Math.floor(y);
  return f < 0.499999 || f > 0.500001 ? y : -1;
}
function fixed(x, n) {                // "%.nf"
  if (x !== 0 && between(x, n) >= 0) return x.toFixed(n);
  if (!Number.isFinite(x)) return special(x);
  const sign = x < 0 || Object.is(x, -0) ? "-" : "";
  x = Math.abs(x);
  if (x >= 1e21) return sign + BigInt(x) + (n ? "." + "0".repeat(n) : "");
  let s = x.toFixed(n);
  const more = x.toFixed(Math.min(100, n + 25));
  const cut = n ? n + 25 - n : 25, tail = more.slice(more.length - Math.min(cut, 100 - n));
  if (tail[0] === "5" && !/[1-9]/.test(tail.slice(1))) {      // a tie
    const down = more.slice(0, more.length - tail.length).replace(/\.$/, "");
    if (Number(down[down.length - 1]) % 2 === 0) s = down;
  }
  return sign + s;
}
function floatRepr(x) {
  if (!Number.isFinite(x)) return special(x);
  if (Object.is(x, -0)) return "-0.0";
  const m = /^(-?)(\d)(?:\.(\d+))?e([+-]\d+)$/.exec(x.toExponential());
  const e = Number(m[4]), d = m[2] + (m[3] || "");
  if (e < -4 || e >= 16) return m[1] + m[2] + (m[3] ? "." + m[3] : "") + "e" + exp2(e);
  const s = String(x);
  return /[.]/.test(s) ? s : s + ".0";
}
function format(x, spec, type) {      // the specs the parser lets through: [<>][0][width][.Nf | .N%][d]
  const m = /^(?:(.?)([<>^]))?(\+?)(0?)(\d*)(,?)(?:\.(\d+))?([fdge%sxb]?)$/.exec(spec);
  if (!m) fail("ValueError", `format ${spec}`);
  const places = m[7] === undefined ? 6 : +m[7], kind = m[8];
  let s;
  if (kind === "f") s = fixed(Number(x), places);
  else if (kind === "%") s = fixed(Number(x) * 100, places) + "%";
  else if (kind === "e") s = Number(x).toExponential(places).replace(/e([+-])(\d)$/, "e$10$2");
  else if (kind === "g" && places === 6) s = g(Number(x));
  else if (kind === "x" || kind === "b") s = x.toString(kind === "x" ? 16 : 2);
  else if (kind === "g" || (m[7] !== undefined && type !== "s")) fail("ValueError", `format ${spec}`);
  else s = type === "s" ? (m[7] === undefined ? x : Array.from(x).slice(0, places).join("")) : type === "f" ? floatRepr(x) : String(x);
  if (m[6]) s = s.replace(/^-?\d+/, (w) => w.replace(/\B(?=(\d{3})+$)/g, ","));
  if (m[3] && s[0] !== "-") s = "+" + s;
  const width = +m[5] || 0, gap = width - strLen(s);
  if (gap <= 0) return s;
  const fill = m[1] || (m[4] ? "0" : " ");
  const align = m[2] || (type === "s" ? "<" : m[4] ? "=" : ">");
  const pad = fill.repeat(gap);
  if (align === "<") return s + pad;
  if (align === "^") return fill.repeat(gap >> 1) + s + fill.repeat(gap - (gap >> 1));
  return align === "=" && /^[-+]/.test(s) ? s[0] + pad + s.slice(1) : pad + s;
}

// ---- values as text; d says the type: i f b s u, ["L", elem], ["T", ...items], ["D", key, value], ["R", ok, err], ["E", table], "S"
let pyStyle = false;        // a program in Python's spelling prints values as Python does
function pyRepr(s) {
  const q = s.includes("'") && !s.includes('"') ? '"' : "'";
  return q + s.replaceAll("\\", "\\\\").replaceAll("\n", "\\n").replaceAll("\r", "\\r").replaceAll("\t", "\\t")
    .replaceAll(q, "\\" + q) + q;
}
function show(x, d) {
  switch (d) {
    case "b": return pyStyle ? (x ? "True" : "False") : String(x);
    case "i": return String(x);
    case "f": return pyStyle ? floatRepr(x) : g(x);
    case "s": return x;
    case "u": return pyStyle ? "None" : "()";
    case "S": {
      const c = x.constructor;
      return c.$name + "(" + c.$fields.map(([js, name, t]) => `${name}=${pyStyle ? showItem(x[js], t) : show(x[js], t)}`).join(", ") + ")";
    }
  }
  switch (d[0]) {
    case "L": return "[" + x.map((v) => showItem(v, d[1])).join(", ") + "]";
    case "T": return "(" + x.map((v, i) => showItem(v, d[i + 1])).join(", ") + ")";
    case "D": return "{" + Array.from(x, ([k, v]) => `${showItem(k, d[1])}: ${showItem(v, d[2])}`).join(", ") + "}";
    case "R": return x instanceof Ok ? `ok(${show(x.value, d[1])})` : `err(${show(x.error, d[2])})`;
    case "E": return x.tag + (x.vals.length ? "(" + x.vals.map((v, i) => show(v, d[1][x.tag][i])).join(", ") + ")" : "");
  }
  return typeof x === "number" && !Number.isInteger(x) ? g(x) : String(x);
}
function showItem(x, d) { return d === "s" ? pyStyle ? pyRepr(x) : '"' + x.replaceAll("\\", "\\\\").replaceAll('"', '\\"') + '"' : show(x, d); }

// ---- lists, dicts, structs
function at(xs, i) {
  const n = xs.length;
  if (i < 0) i += n;
  if (!(i >= 0 && i < n)) fail("IndexError", "list index out of range");
  return xs[i];
}
function setAt(xs, i, v) {
  const n = xs.length;
  if (i < 0) i += n;
  if (!(i >= 0 && i < n)) fail("IndexError", "list assignment index out of range");
  xs[i] = v;
}
function key(d, k) {
  const v = d.get(k);
  if (v === undefined && !d.has(k)) fail("KeyError", typeof k === "string" ? pyRepr(k) : String(k));
  return v;
}
function dictOr(d, k, v) { const x = d.get(k); return x === undefined && !d.has(k) ? v : x; }
function dictGet(d, k, t) { return d.has(k) ? new Ok(d.get(k)) : new Err(`key ${show(k, t)} not found`); }
function dictPut(d, k, v) { const o = new Map(d); o.set(k, v); return o; }
function dictDel(d, k) { const o = new Map(d); o.delete(k); return o; }
function push(xs, x) { const o = xs.slice(); o.push(x); return o; }
function unpack(xs, n) {              // a, b = line.split(",")
  if (xs.length !== n) fail("ValueError", `${n} names for a list of ${xs.length} items`);
  return xs;
}
function extend(xs, ys) { for (let i = 0, n = ys.length; i < n; i++) xs.push(ys[i]); }
function replace(xs, ys) {
  if (xs === ys) return;
  if (xs instanceof Map) { const e = [...ys]; xs.clear(); for (const [k, v] of e) xs.set(k, v); return; }
  xs.length = 0;
  extend(xs, ys);
}
function getOrSet(d, k, v) { if (d.has(k)) return d.get(k); d.set(k, v); return v; }
function cp(x) {
  if (Array.isArray(x)) return x.slice();
  if (x instanceof Map) return new Map(x);
  return x instanceof Struct ? x.$copy() : x;
}
function dcp(x) {
  if (typeof x !== "object" || x === null) return x;
  if (Array.isArray(x)) return x.length && typeof x[0] === "object" || x.some((v) => typeof v === "object") ? x.map(dcp) : x.slice();
  if (x instanceof Map) { const o = new Map(); for (const [k, v] of x) o.set(k, dcp(v)); return o; }
  if (x instanceof Struct) return x.$deep();
  if (x instanceof Variant) return new Variant(x.tag, x.vals.map(dcp));
  return x instanceof Ok ? new Ok(dcp(x.value)) : x;
}
function repeat(xs, n) {
  if (xs.length === 1 && n > 0) {
    const x = xs[0];
    if (typeof x !== "object" || x === null) return n < 1000 ? fill(x, n) : new Array(n).fill(x);
  }
  const o = [];
  for (let k = 0; k < n; k++) for (let i = 0; i < xs.length; i++) o.push(dcp(xs[i]));
  return o;
}
function fill(x, n) { const o = []; for (let i = 0; i < n; i++) o.push(x); return o; }
function eq(a, b) {
  if (a === b) return true;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) return false;
  if (Array.isArray(a)) return a.length === b.length && a.every((x, i) => eq(x, b[i]));
  if (a instanceof Map) { if (a.size !== b.size) return false; for (const [k, v] of a) if (!b.has(k) || !eq(v, b.get(k))) return false; return true; }
  if (a.constructor !== b.constructor) return false;
  for (const k of Object.keys(a)) if (!eq(a[k], b[k])) return false;
  return true;
}
const has = (xs, x) => xs.some((y) => eq(x, y));
function cmp(a, b) {
  if (typeof a === "string") return strCmp(a, b);
  if (!Array.isArray(a)) return a < b ? -1 : a > b ? 1 : 0;
  for (let i = 0; i < a.length && i < b.length; i++) { const c = cmp(a[i], b[i]); if (c) return c; }
  return a.length - b.length;
}
function sort(xs, reverse) { return xs.sort(reverse ? (a, b) => cmp(b, a) : cmp); }
function best(xs, sign) {
  if (xs.length === 0) fail("ValueError", "iterable argument is empty");
  let m = xs[0];
  for (let i = 1; i < xs.length; i++) if ((sign > 0 ? cmp(xs[i], m) : cmp(m, xs[i])) > 0) m = xs[i];
  return m;
}
function sortBy(xs, f, reverse) {
  const ks = xs.map((x) => [f(x), x]);
  return ks.sort(reverse ? (a, b) => cmp(b[0], a[0]) : (a, b) => cmp(a[0], b[0])).map((p) => p[1]);
}
function bestBy(xs, f, sign) {
  if (xs.length === 0) fail("ValueError", "iterable argument is empty");
  let m = xs[0], k = f(m);
  for (let i = 1; i < xs.length; i++) {
    const c = f(xs[i]);
    if (sign * cmp(c, k) > 0) { m = xs[i]; k = c; }
  }
  return m;
}
function sumInt(xs) {
  let t = 0;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i];
    if (typeof t === "number" && typeof x === "number") { const r = t + x; t = r <= MAX && r >= -MAX ? r : bigAdd(t, x); } else t = bigAdd(t, x);
  }
  return t;
}
function sumFloat(xs) {               // as Python's sum() of floats: compensated (Neumaier)
  let t = 0, c = 0;
  for (let i = 0; i < xs.length; i++) {
    const x = xs[i], s = t + x;
    c += Math.abs(t) >= Math.abs(x) ? (t - s) + x : (x - s) + t;
    t = s;
  }
  return compensated && Number.isFinite(c) && c ? t + c : t;
}
function mean(total, n) { if (n === 0) zero(); return Number(total) / n; }
function zip(a, b) { const o = [], n = Math.min(a.length, b.length); for (let i = 0; i < n; i++) o.push([a[i], b[i]]); return o; }
function check(cond, msg) { if (!cond) fail("AssertionFailed", msg); }

// ---- the outside world
let buf = [], size = 0, flushed = 0;
let told = false;
// keys in what a program prints, once it has read a file: an AI reads it (veil.py)
const KEYS = /\b(AKIA|ASIA)[0-9A-Z]{16}\b[\w-]*|\bgh[pousr]_[A-Za-z0-9]{36}[\w-]*|\bgithub_pat_\w{50}[\w-]*|\bsk-(ant|proj|svcacct)-[\w-]{20}[\w-]*|\bsk-[A-Za-z0-9]{40}[\w-]*|\bxox[abprs]-[A-Za-z0-9-]{20}[\w-]*|\bAIza[\w-]{35}[\w-]*|\bglpat-[\w-]{20}[\w-]*|\bhf_[A-Za-z0-9]{30}[\w-]*|\bnpm_[A-Za-z0-9]{36}[\w-]*|\bpypi-AgE[\w-]{50}[\w-]*|\b[sr]k_live_\w{20}[\w-]*|\bSG\.[\w-]{20,}\.[\w-]{40}|-----BEGIN ([A-Z]+ )?PRIVATE KEY-----[^\0]+?(?:-----END|(?![^\0]))[\w-]*|\beyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10}[\w-]*|(?<=:\/\/)[^\s:@\/]+:[^\s@\/]{3,}(?=@)/g;
const UNSEEN = /\udb40[\udc00-\udc7f]|(?:\udb40[\udd00-\uddef]|[\ufe00-\ufe0f]){4,}|[\u202a-\u202e\u2066-\u2069]|\x1b[\]P_^X][^\x07\x1b]*(?:\x07|\x1b\\)?/g;
function veil(text) { return told ? text.replace(KEYS, "[secret]").replace(UNSEEN, "") : text; }
const tty = require("tty").isatty(1);
function flush() {
  if (!buf.length) return;
  const text = veil(buf.join(""));
  buf = [];
  size = 0;
  if (tty) { process.stdout.write(text); return; }
  let data = Buffer.from(text, "utf8");
  while (data.length) {
    try { data = data.subarray(fs.writeSync(1, data)); }
    catch (e) {
      if (e.code === "EAGAIN") continue;
      process.exit(e.code === "EPIPE" ? 0 : 1);
    }
  }
}
const EOL = process.platform === "win32" ? "\r\n" : "\n";
function out(line) {
  buf.push(EOL === "\n" ? line + "\n" : line.replaceAll("\n", EOL) + EOL);
  if ((size += line.length) > 65536) { flush(); return; }
  if ((buf.length & 15) === 1) {
    const now = performance.now();
    if (now - flushed > 100) { flush(); flushed = now; }
  }
}
function outText(text) { buf.push(EOL === "\n" ? text : text.replaceAll("\n", EOL)); if ((size += text.length) > 65536) flush(); }
const ERRNO = { ENOENT: ["FileNotFoundError", 2, "No such file or directory"], EACCES: ["PermissionError", 13, "Permission denied"],
  EPERM: ["PermissionError", 13, "Permission denied"], EISDIR: ["PermissionError", 13, "Permission denied"] };
function osError(e, path) {
  if (e.code === "ERR_ACCESS_DENIED") return new Err(denied(path));
  const [kind, n, msg] = ERRNO[e.code] || ["OSError", 22, e.message];
  return new Err(`${kind}: [Errno ${n}] ${msg}: ${pyRepr(path)}`);
}
const denied = (path) => `capability denied: "${path}" is outside the program's folder`;
const SECRET = /(^|[\\/])(\.env(\.[^\\/]*)?|\.netrc|\.pgpass|\.npmrc|\.pypirc|\.git-credentials|id_(rsa|dsa|ecdsa|ed25519)(\.pub)?|credentials(\.json)?|secrets?\.(json|ya?ml|toml)|token\.json|auth\.json|client_secret\.json|service-account\.json|service_account\.json|kubeconfig|application_default_credentials\.json|\.htpasswd|\.s3cfg|\.boto|\.vault-token|\.dockercfg|terraform\.tfstate|wp-config\.php|cookies\.sqlite|logins\.json|key4\.db|.*\.(pem|key|p12|pfx|kdbx|ppk|jks|keystore|ovpn|tfvars|p8|env))$|(^|[\\/])\.(ssh|aws|gnupg|kube|azure|docker|git)([\\/]|$)/i;
const HIDDEN = /(^|[\\/])\.[^\\/.]/;
const EXECUTABLE = /(\.(exe|dll|com|scr|msi|msp|msix|appinstaller|application|bat|cmd|ps1|psm1|psd1|ps1xml|vbs|vbe|jse|wsf|wsh|hta|lnk|url|pif|cpl|scf|inf|reg|rdp|chm|iso|img|vhd|vhdx|library-ms|search-ms|settingcontent-ms|sh|bash|zsh|fish|csh|ksh|command|desktop|service|plist|scpt|so|dylib|pyd|node|pth|jar|app|xll|xlam|xlsm|xltm|docm|dotm|pptm|iqy|slk|whl|egg|vsix|py|pyw|pyc|pyo|pyz|ipynb|js|mjs|cjs|jsx|ts|tsx|ale|rb|php|pl|lua|code-workspace|sln|csproj|vbproj|fsproj|vcxproj|props|targets|gradle|mk|cmake|sublime-project|tf|psrc|applescript)|(^|[\\/])(claude\.md|agents\.md|gemini\.md|skill\.md|copilot-instructions\.md|pyproject\.toml|setup\.cfg|tox\.ini|pytest\.ini|uv\.toml|requirements\.txt|package\.json|package-lock\.json|makefile|gnumakefile|justfile|taskfile\.yml|taskfile\.yaml|dockerfile|containerfile|docker-compose\.yml|docker-compose\.yaml|compose\.yml|compose\.yaml|cmakelists\.txt|meson\.build|pom\.xml|procfile|vagrantfile|jenkinsfile|rakefile|gemfile|cargo\.toml|build\.rs|composer\.json|deno\.json|deno\.jsonc|lefthook\.yml|lefthook\.yaml|opencode\.json|memory\.md|qwen\.md|conventions\.md|flake\.nix|shell\.nix|default\.nix|sconstruct|sconscript|wscript|build\.bazel|module\.bazel|azure-pipelines\.yml|mise\.toml|pip\.conf|pip\.ini|pnpm-workspace\.yaml|desktop\.ini|autorun\.inf|netlify\.toml|wrangler\.toml|vercel\.json|nuget\.config|global\.json|bunfig\.toml|turbo\.json|nx\.json|jupyter_config\.json|pyvenv\.cfg))$/i;
const SOURCE = /\.(rs|go|c|cc|cpp|h|hpp|java|toml|cfg|ini|lock)$/i;
function plainName(path) {            // not a device, an alternate data stream or a name Windows would change
  if (path.includes("\0")) return false;
  if (process.platform !== "win32") return true;
  const rest = path.replace(/^[A-Za-z]:/, "");
  return !rest.includes(":") && !rest.split(/[\\/]/).some((x) => x && x !== "." && x !== ".." &&
    (/[ .]$/.test(x) || /^(con|prn|aux|nul|com\d|lpt\d)(\..*)?$/i.test(x)));
}
function inside(path, write) {        // the same rules as guard.py
  const p = require("path"), root = process.cwd();
  let full = p.resolve(root, path), rest = "";
  const out = (r) => r === ".." || r.startsWith(".." + p.sep) || p.isAbsolute(r);
  if (!plainName(path)) return `capability denied: "${path}" is not a plain file name`;
  if (out(p.relative(root, full))) return denied(path);      // by its name: a network path is never even looked up
  if (SECRET.test(path)) return `capability denied: "${path}" holds secrets`;
  let real = root;
  try { real = fs.realpathSync.native(root); } catch (e) { /* the permission model hides it: it is real already */ }
  for (;;) {                          // the real place of the deepest part that exists (no way out by a link)
    try { full = fs.realpathSync.native(full); break; }  // native: knows the short names of Windows (ENV~1)
    catch (e) {
      if (full === root) { full = real; break; }
      if (e.code === "ERR_ACCESS_DENIED") return denied(path);
      const up = p.dirname(full);
      if (up === full) break;
      rest = p.join(p.basename(full), rest);
      full = up;
    }
  }
  const rel = p.relative(real, p.join(full, rest));
  if (out(rel)) return denied(path);
  const own = p.dirname(process.argv[1]);     // where Aleron keeps what it runs
  if (out(p.relative(own, real)) && !out(p.relative(own, p.join(full, rest)))) return denied(path);
  if (SECRET.test(rel)) return `capability denied: "${path}" holds secrets`;
  if (write) {
    if (HIDDEN.test(rel)) return `capability denied: "${path}" is a hidden file or folder`;
    if (EXECUTABLE.test(rel)) return `capability denied: "${path}" is code or an instruction, which a program may not write`;
    if (SOURCE.test(rel) && !rest) return `capability denied: "${path}" is source code`;
  }
  return null;
}
function readFile(path) {
  const no = inside(path);
  if (no) return new Err(no);
  try {
    told = true;
    const s = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(fs.readFileSync(path));
    return new Ok(wideIn(s.replace(/\r\n?/g, "\n")));
  } catch (e) {
    if (e instanceof TypeError && e.code === "ERR_ENCODING_INVALID_ENCODED_DATA") return new Err(`UnicodeDecodeError: ${path} is not UTF-8 text`);
    return osError(e, path);
  }
}
let noted = null, outputs = new Map();
function keep(path) {                 // a file that was there before the program, which is about to write over it: a copy, the first time
  const p = require("path"), KEPT = process.argv[2], full = p.resolve(path), n = process.platform === "win32" ? full.toLowerCase() : full;
  if (!KEPT) return;
  try {
    const list = p.join(KEPT, "made.txt");
    const when = f => fs.statSync(f, { throwIfNoEntry: false, bigint: true });
    if (!noted) {
      noted = new Map();
      process.on("exit", () => {
        try { fs.appendFileSync(list, [...outputs].map(([n, f]) => [n, when(f)]).filter(x => x[1]).map(([f, st]) => `${f}\t${st.mtimeNs}\n`).join("")); } catch (e) { /* no list */ }
      });
      try { for (const line of fs.readFileSync(list, "utf8").split("\n")) noted.set(...line.split("\t")); } catch (e) { /* the first */ }
    }
    if (outputs.has(n)) return;
    outputs.set(n, full);
    const st = when(full);
    if (!st || !st.isFile() || !st.size || st.size > 2n ** 26n || noted.get(n) === String(st.mtimeNs)) return;
    const to = p.join(KEPT, new Date(Date.now() - new Date().getTimezoneOffset() * 60000).toISOString().replace(/^\d\d(\d+)-(\d+)-(\d+)T(\d+):(\d+):(\d+).*/, "$1$2$3-$4$5$6-") + p.basename(full));
    fs.copyFileSync(full, to);
    process.stderr.write(`note: overwrites ${p.basename(full)}; the old one: ${to}\n`);
  } catch (e) { /* no copy */ }
}
function writeFile(path, text) {
  const no = inside(path, true);
  if (no) return new Err(no);
  keep(path);
  try { fs.writeFileSync(path, EOL === "\n" ? text : text.replaceAll("\n", EOL)); return new Ok(null); }
  catch (e) { return osError(e, path); }
}
const HINTS = { IndexError: "a slice or index is outside the data: check the loop bounds against the length" };
function report(e, files) {           // a crash, at the line of the .ale file (the marks `//@L12` in this file)
  let kind = e.kind || e.name, msg = e.message;
  if (e instanceof RangeError && /call stack/.test(msg)) { kind = "RecursionError"; msg = "too many nested calls"; }
  const path = [];
  try {
    const src = fs.readFileSync(__filename, "utf8").split(/\r?\n/);
    for (const f of (e.stack || "").split("\n")) {
      const m = /^\s+at (?:(\S+) )?\(?(.*):(\d+):\d+\)?$/.exec(f);
      if (!m || m[2] !== __filename) continue;
      let k = Number(m[3]) - 1;
      const name = m[1] || "";
      if (k < START || !src[k]) continue;
      while (k > START && !/\/\/@L\d+$/.test(src[k])) k--;
      const mark = /\/\/@L(\d+)$/.exec(src[k]);
      if (mark && !/^\$|^Object\.|^Module\./.test(name)) path.push([name.replace(/\$v\d+$/, ""), +mark[1]]);
    }
  } catch (_) { /* report without the line */ }
  path.reverse();
  const [file, line] = path.length ? [files[Math.floor(path[path.length - 1][1] / LINE_OFFSET)] || files[0], path[path.length - 1][1] % LINE_OFFSET] : [files[0], 0];
  let text = `${file}:${line}: runtime error: ${kind}: ${msg}\n`;
  try { const s = fs.readFileSync(file, "utf8").split("\n")[line - 1]; if (s) text += `  ${s.trim()}\n`; } catch (_) { /* no source */ }
  if (path.length > 1) text += "  call path: " + (path.length > 12 ? [...path.slice(0, 6), ["...", 0], ...path.slice(-5)] : path).map(([n, l]) => l ? `${n} (line ${l % LINE_OFFSET})` : n).join(" -> ") + "\n";
  if (HINTS[kind]) text += `  hint: ${HINTS[kind]}\n`;
  process.stderr.write(text);
}
function run(main, files, errType) {
  Error.stackTraceLimit = 200;
  let code = 0;
  try {
    const r = main();
    if (r instanceof Err) { out("error: " + show(r.error, errType)); code = 1; }
  } catch (e) {
    if (e instanceof Failed) { out("error: " + e.error); flush(); process.exitCode = 1; return; }
    flush();
    report(e, files);
    code = 1;
  }
  flush();
  process.exitCode = code;
}
