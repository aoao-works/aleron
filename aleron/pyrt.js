// Runtime of pyjs.py: Python programs on Node.js, after rt.js. A value of Python is a value of JS:
//   int: number, BigInt past 2^53; float: number; which of the two a number is, pyjs.py knows from the program.
//   str, bool, None: string, boolean, null. list, tuple: Array. dict: Map. set: Set. (TMap, TSet: tuples as keys)
// Where the two languages would differ, and wherever an exception leaves the program, `deopt` gives up: the program
// is run again by Python, which leaves out what has been printed already.
const DEOPT = 0x40000000, SMALL = 97, ONE = 98, QUICK = 96;   // exit codes that launch.py knows
class Deopt extends Error {}
function deopt(why) { throw new Deopt(why); }
const U = (x) => (x === undefined ? deopt("a name without a value") : x);

// A loop of Python that breaks leaves the generator as it is: nothing for JS to close.
Object.getPrototypeOf(function* () {}).prototype.return = undefined;

// ---- exceptions
class PyObj {}
class BaseException extends PyObj { __init___(...a) { this.args_ = a; } }
const E = { BaseException };
for (const [n, b] of [["Exception", "BaseException"], ["ArithmeticError", "Exception"], ["LookupError", "Exception"], ["ValueError", "Exception"],
  ["TypeError", "Exception"], ["RuntimeError", "Exception"], ["SyntaxError", "Exception"], ["OSError", "Exception"], ["AssertionError", "Exception"], ["AttributeError", "Exception"],
  ["NameError", "Exception"], ["StopIteration", "Exception"], ["EOFError", "Exception"], ["MemoryError", "Exception"], ["SystemExit", "BaseException"],
  ["KeyboardInterrupt", "BaseException"], ["ZeroDivisionError", "ArithmeticError"], ["OverflowError", "ArithmeticError"], ["IndexError", "LookupError"],
  ["KeyError", "LookupError"], ["NotImplementedError", "RuntimeError"], ["RecursionError", "RuntimeError"], ["FileNotFoundError", "OSError"],
  ["PermissionError", "OSError"], ["TimeoutError", "OSError"], ["ConnectionError", "OSError"], ["UnicodeDecodeError", "ValueError"]])
  E[n] = { [n]: class extends E[b] {} }[n];
function raise(kind, msg) { const e = new E[kind](); e.args_ = msg === undefined ? [] : [msg]; if (msg === undefined) e.sys = true; throw e; }
function exc(e) {                     // what an `except` may catch
  if (e instanceof BaseException) return e;
  if (e instanceof AleError && E[e.kind]) { const x = new E[e.kind](); x.args_ = [e.message]; x.sys = true; return x; }
  throw e;
}
function thrown(e) {
  if (typeof e !== "function") return e instanceof BaseException ? e : deopt("raise");
  const x = new e();
  x.args_ = [];
  x.__init___();
  return x;
}
function mkexc(C, ...a) { const o = new C(); o.args_ = a; o.__init___(...a); return o; }
function mkexit(code) { throw mkexc(E.SystemExit, code); }
function excStr(e) {
  if (e.__str___) return e.__str___();
  const a = e.args_;
  if (e.sys || a.length > 1) deopt("the text of an exception");
  if (a.length === 0) return "";
  if (typeof a[0] !== "string") deopt("the text of an exception");
  return e instanceof E.KeyError ? repr(a[0]) : a[0];
}
function excRepr(e) {
  if (e.__repr___) return e.__repr___();
  if (e.sys || e.args_.length > 1 || e.args_.length && typeof e.args_[0] !== "string") deopt("the text of an exception");
  return e.constructor.name.replace(/_$/, "") + "(" + e.args_.map((x) => repr(x)).join(", ") + ")";
}

// ---- numbers
const INTS = (a, b) => Number.isInteger(a) && Number.isInteger(b);
function add(a, b) { if (typeof a === "number" && typeof b === "number") { const r = a + b; if (r <= MAX && r >= -MAX) return r; } return bigAdd(a, b); }
function sub(a, b) { if (typeof a === "number" && typeof b === "number") { const r = a - b; if (r <= MAX && r >= -MAX) return r; } return bigSub(a, b); }
function mul(a, b) { if (typeof a === "number" && typeof b === "number") { const r = a * b; if (r <= MAX && r >= -MAX) return r + 0; } return bigMul(a, b); }
const exact = (r, a, b) => (r <= MAX && r >= -MAX || !INTS(a, b) ? r : deopt("int or float"));
const isNum = (x) => typeof x === "number" || typeof x === "boolean";
function div(a, b) {
  if (typeof a === "number" && typeof b === "number" && b !== 0) return a / b;
  if (typeof a === "bigint" || typeof b === "bigint") deopt("a division of large ints");
  if (!isNum(a) || !isNum(b)) return dop("truediv", "/", a, b);
  if (b == 0) raise("ZeroDivisionError", "division by zero");
  return a / b;
}
function idiv(a, b) { return div(typeof a === "number" ? a + 0 : a, b); }       // of ints, which have no -0
function fdiv(a, b) {
  if (typeof a === "number" && typeof b === "number" && b !== 0) return Math.floor(a / b) + 0;
  if (b == 0) raise("ZeroDivisionError");
  return bigDiv(a, b);
}
function mod(a, b) {
  if (typeof a === "number" && typeof b === "number" && b !== 0) { const r = a % b; return r !== 0 ? ((r < 0) !== (b < 0) ? r + b : r) : 0; }
  if (b == 0) raise("ZeroDivisionError");
  return bigMod(a, b);
}
function fmodp(a, b) { a = Number(a); b = Number(b); if (b === 0) raise("ZeroDivisionError"); return Number.isFinite(b) && Number.isFinite(a) ? fmod(a, b) : deopt("% of inf"); }
function ffdiv(a, b) {
  a = Number(a); b = Number(b);
  if (b === 0) raise("ZeroDivisionError");
  if (!Number.isFinite(a) || !Number.isFinite(b)) deopt("// of inf");
  const m = a % b;
  let d = (a - m) / b;
  if (m !== 0 && (b < 0) !== (m < 0)) d -= 1;
  if (d === 0) return 0 * (a / b);
  const f = Math.floor(d);
  return d - f > 0.5 ? f + 1 : f;
}
const low = (a) => a | 0;             // the low 32 bits of a safe int: ToInt32 is exact there
function mulmod(a, b, c, m) {         // (a * b + c) % m
  if (typeof a === "number" && typeof b === "number" && typeof c === "number" && typeof m === "number" && m > 0) {
    const p = a * b + c;
    if (p <= MAX && p >= -MAX) return mod(p, m);
    if (m <= 4294967296 && Number.isInteger(Math.log2(m))) return ((Math.imul(low(a), low(b)) + low(c)) >>> 0) % m;
    if (m < 1073741824 && a >= 0 && b >= 0 && c >= 0 && a < m && b < m && c < m) {
      const q = Math.floor(p / m);
      let r = (Math.imul(low(a), low(b)) + low(c) - Math.imul(low(q), m)) | 0;
      while (r < 0) r += m;
      while (r >= m) r -= m;
      return r;
    }
  }
  return mod(add(mul(a, b), c), m);
}
function ipowd(a, b) {
  if (b < 0) deopt("a negative power");
  if (b === 2) return mul(a, a);
  return ipow(a, b);
}
function powf(a, b) {
  a = Number(a); b = Number(b);
  if (b === 2) { const r = a * a; if (Number.isFinite(r)) return r; }
  if (a === 0 && b < 0) raise("ZeroDivisionError");
  if (a < 0 && Number.isFinite(b) && !Number.isInteger(b)) deopt("a complex number");
  const r = b === 0 || a === 1 ? 1 : b === 0.5 ? Math.sqrt(a) : a ** b;
  if (!Number.isFinite(r) && Number.isFinite(a) && Number.isFinite(b)) deopt("a large power");
  return r;
}
function powm(a, b) { return isNum(a) && isNum(b) ? (INTS(a, b) ? (b >= 0 && Math.abs(a ** b) <= MAX ? a ** b : deopt("int or float")) : powf(a, b)) : dop("pow", "**", a, b); }
function pow3(a, b, m) {
  if (b < 0) {
    if (m <= 0) deopt("a negative power");
    let r = BigInt(m), s = BigInt(mod(a, m)), u = 0n, v = 1n;
    while (s) { const q = r / s; [r, s] = [s, r - q * s]; [u, v] = [v, u - q * v]; }
    if (r !== 1n) raise("ValueError", "base is not invertible for the given modulus");
    a = mod(norm(u), m);
    b = -b;
  }
  let r = 1, x = mod(a, m);
  if (typeof b === "bigint") {
    let y = BigInt(x), o = 1n;
    const w = BigInt(m);
    for (; b > 0n; b >>= 1n) { if (b & 1n) o = o * y % w; y = y * y % w; }
    return mod(norm(o), m);
  }
  while (b > 0) { if (b % 2 === 1) r = mulmod(r, x, 0, m); b = Math.floor(b / 2); if (b > 0) x = mulmod(x, x, 0, m); }
  return mod(r, m);
}
const nn = (a, b) => typeof a === "number" && typeof b === "number" && a >= 0 && b >= 0;
const hi = (a) => Math.floor(a / 4294967296);
function band(a, b) {
  if (small(a, b)) return a & b;
  if (typeof a === "boolean" && typeof b === "boolean") return a && b;
  if (nn(a, b)) return (hi(a) & hi(b)) * 4294967296 + ((low(a) & low(b)) >>> 0);
  return norm(BigInt(a) & BigInt(b));
}
function bor(a, b) {
  if (small(a, b)) return a | b;
  if (typeof a === "boolean" && typeof b === "boolean") return a || b;
  if (nn(a, b)) return (hi(a) | hi(b)) * 4294967296 + ((low(a) | low(b)) >>> 0);
  return norm(BigInt(a) | BigInt(b));
}
function bxor(a, b) {
  if (small(a, b)) return a ^ b;
  if (typeof a === "boolean" && typeof b === "boolean") return a !== b;
  if (nn(a, b)) return (hi(a) ^ hi(b)) * 4294967296 + ((low(a) ^ low(b)) >>> 0);
  return norm(BigInt(a) ^ BigInt(b));
}
function lsh(a, b) {
  if (b < 0) raise("ValueError", "negative shift count");
  if (b < 31 && (a | 0) === a) { const r = a << b; if (r >> b === a) return r; }
  if (b < 53 && typeof a === "number") { const r = a * 2 ** b; if (r <= MAX && r >= -MAX) return r; }
  return norm(BigInt(a) << BigInt(b));
}
function rsh(a, b) {
  if (b < 0) raise("ValueError", "negative shift count");
  if (small(a, b)) return b > 31 ? (a < 0 ? -1 : 0) : a >> b;
  if (typeof a === "number" && b < 1000) return Math.floor(a / 2 ** Number(b));
  return norm(BigInt(a) >> BigInt(b));
}
const inv = (a) => (typeof a === "bigint" ? norm(-a - 1n) : -1 - a);
const neg = (a) => (typeof a === "bigint" ? norm(-a) : 0 - a);
function bitLen(x) { return x == 0 ? 0 : iabs2(x).toString(2).length; }
const cutPre = (s, x) => (s.startsWith(x) ? s.slice(x.length) : s), cutSuf = (s, x) => (s.endsWith(x) ? s.slice(0, s.length - x.length) : s);
const iabs2 = (x) => (x < 0 ? (typeof x === "bigint" ? norm(-x) : -x) : typeof x === "boolean" ? Number(x) : x);
const big = (x) => (Number.isSafeInteger(x) ? x + 0 : norm(BigInt(x)));
function roundi(x) { return Number.isFinite(x) ? big(round(x)) : toIntp(x); }
function roundn(x, n) {               // a float
  const y = between(x, n);
  if (y >= 0) { const k = Math.floor(y + 0.5); return (x < 0 || Object.is(x, -0) ? -k : k) / TENS[n]; }
  if (!Number.isFinite(x)) return x;
  if (n < 0 || n > 20 || Math.abs(x) >= 1e21) deopt("round");
  return Number(fixed(x, n));
}
function roundm(x, n) { return Number.isInteger(x) && Math.abs(x) <= MAX && n >= 0 ? x : roundn(x, n); }
function roundin(x, n) { return n >= 0 ? x : deopt("round"); }
function asInt(x) { return typeof x === "number" && Number.isInteger(x) ? x : typeof x === "boolean" ? Number(x) : deopt("an int"); }
function toIntp(x) {
  if (x <= MAX && x >= -MAX) return Math.trunc(x) + 0;
  if (Number.isNaN(x)) raise("ValueError", "cannot convert float NaN to integer");
  if (!Number.isFinite(x)) raise("OverflowError", "cannot convert float infinity to integer");
  return big(Math.trunc(x));
}
function intOf(x) {
  if (typeof x === "number") return toIntp(x);
  if (typeof x === "string") {
    if (x.length < 16 && /^[0-9]+$/.test(x)) return Number(x);
    const r = parseInt_(x);
    return r instanceof Ok ? r.value : raise("ValueError", `invalid literal for int() with base 10: ${pyRepr(ascii(x)).slice(0, 200)}`);
  }
  if (typeof x === "boolean") return Number(x);
  if (typeof x === "bigint") return x;
  return x instanceof PyObj && x.__int___ ? x.__int___() : deopt("int()");
}
function intBase(s, b) {
  let t = strTrim(s).toLowerCase();
  const p = { 16: "0x", 2: "0b", 8: "0o" }[b];
  let sg = 1;
  if (t[0] === "-" || t[0] === "+") { if (t[0] === "-") sg = -1; t = t.slice(1); }
  if (p && t.startsWith(p)) t = t.slice(2);
  if (b < 2 || b > 36) deopt("int()");
  const digits = "0123456789abcdefghijklmnopqrstuvwxyz".slice(0, b);
  if (!t || [...t].some((c) => !digits.includes(c))) { if (t.includes("_") || ascii(t) !== t) deopt("int()"); raise("ValueError", `invalid literal for int() with base ${b}: ${pyRepr(s).slice(0, 200)}`); }
  const n = parseInt(t, b);
  if (!Number.isSafeInteger(n)) deopt("a large int");
  return sg * n + 0;
}
function floatOf(x) {
  if (typeof x === "number") return x + 0;
  if (typeof x === "string") { const r = parseFloat_(x); return r instanceof Ok ? r.value : raise("ValueError", `could not convert string to float: ${pyRepr(ascii(x))}`); }
  return typeof x === "bigint" || typeof x === "boolean" ? Number(x) : deopt("float()");
}
function sumi(xs, t) {
  for (const x of xs) {
    if (typeof t === "number" && typeof x === "number") { const r = t + x; t = r <= MAX && r >= -MAX ? r : bigAdd(t, x); }
    else if (typeof x === "boolean" && typeof t === "number" && t < MAX) t += +x;
    else if (prim(x)) t = bigAdd(t, x);
    else deopt("sum()");
  }
  return t;
}
function sumf(xs) {                   // floats (and ints among them): compensated, as Python's sum()
  let t = 0, c = 0, f = false;
  for (const x of xs) {
    if (typeof x !== "number") { if (typeof x === "boolean") continue; deopt("sum()"); }
    f = true;
    const s = t + x;
    c += Math.abs(t) >= Math.abs(x) ? (t - s) + x : (x - s) + t;
    t = s;
  }
  return compensated && Number.isFinite(c) && c ? t + c : t;
}
function summ(xs, t) {                // ints and floats: Python compensates from the first float on
  let c = 0, f = !Number.isInteger(t);
  for (const x of xs) {
    if (typeof x !== "number") deopt("sum()");
    const s = t + x;
    if (!f) { if (INTS(t, x)) { if (Math.abs(s) > MAX) deopt("sum()"); t = s; continue; } f = true; }
    c += Math.abs(t) >= Math.abs(x) ? (t - s) + x : (x - s) + t;
    t = s;
  }
  return compensated && f && Number.isFinite(c) && c ? t + c : t;
}
function sumAny(xs, t) { for (const x of xs) t = dadd(t, x); return t; }
function gcd(a, b) { a = iabs2(a); b = iabs2(b); while (b) { const t = mod(a, b); a = b; b = t; } return a; }
function lcm(a, b) { return a === 0 || b === 0 ? 0 : iabs2(mul(fdiv(a, gcd(a, b)), b)); }
function isqrt(n) {
  if (n < 0) raise("ValueError", "isqrt() argument must be nonnegative");
  if (typeof n !== "number") deopt("a large isqrt");
  let r = Math.floor(Math.sqrt(n));
  while (r * r > n) r--;
  while ((r + 1) * (r + 1) <= n) r++;
  return r;
}
function factorial(n) { if (n < 0 || !Number.isInteger(n)) raise("ValueError"); let r = 1; for (let i = 2; i <= n; i++) r = mul(r, i); return r; }
function comb(n, k) { if (k < 0 || n < 0) raise("ValueError"); if (k > n) return 0; k = Math.min(k, n - k); let r = 1; for (let i = 1; i <= k; i++) r = fdiv(mul(r, n - k + i), i); return r; }
function perm(n, k) { if (k < 0 || n < 0) raise("ValueError"); if (k > n) return 0; let r = 1; for (let i = 0; i < k; i++) r = mul(r, n - i); return r; }
function prod(xs) { let r = 1; for (const x of xs) r = mul(r, x); return r; }
function fsqrt(x) { x = Number(x); if (x < 0) raise("ValueError"); return Math.sqrt(x); }
function sqr(x) { const t = x * 134217729, h = t - (t - x), l = x - h, p = x * x; return [p, ((h * h - p) + 2 * h * l) + l * l]; }
function hypot(...v) {                // as vector_norm in CPython's mathmodule.c
  let m = 0, nan = false;
  v = v.map((x) => { x = Math.abs(Number(x)); if (Number.isNaN(x)) nan = true; else if (x > m) m = x; return x; });
  if (m === Infinity || nan) return m === Infinity ? m : NaN;
  if (m === 0 || v.length <= 1) return m;
  if (m < 1e-300 || m > 1e300) deopt("a length");
  let s = 2 ** -(Math.floor(Math.log2(m)) + 1);
  if (m * s >= 1) s /= 2; else if (m * s < 0.5) s *= 2;
  let c = 1, f = 0, g = 0;
  const put = (p, l) => { const n = c + p; g += p - (n - c); c = n; f += l; };
  for (const x of v) { const [p, l] = sqr(x * s); put(p, l); }
  let h = Math.sqrt(c - 1 + (f + g));
  const [p, l] = sqr(h);
  put(-p, -l);
  h += (c - 1 + (f + g)) / (2 * h);
  return h / s;
}
function flog(x, b) { if (x <= 0) raise("ValueError"); const r = Math.log(Number(x)); return b === undefined ? r : r / Math.log(Number(b)); }
function flog2(x) { if (x <= 0) raise("ValueError"); return Math.log2(Number(x)); }
function flog10(x) { if (x <= 0) raise("ValueError"); return Math.log10(Number(x)); }
function fexp(x) { const r = Math.exp(Number(x)); if (r === Infinity && x !== Infinity) raise("OverflowError"); return r; }
function isclose(a, b) { return a === b || Math.abs(a - b) <= 1e-9 * Math.max(Math.abs(a), Math.abs(b)); }
function divmod(a, b) { return [fdiv(a, b), mod(a, b)]; }

// ---- operators on values whose kinds are not known
function dop(name, sign_, a, b) {
  if (a instanceof PyObj && a[`__${name}___`]) return a[`__${name}___`](b);
  if (b instanceof PyObj && b[`__r${name}___`]) return b[`__r${name}___`](a);
  return deopt(`${sign_} of two values`);
}
function dadd(a, b) {
  if (typeof a === "number" && typeof b === "number") return exact(a + b, a, b);
  if (typeof a === "string" && typeof b === "string") return a + b;
  if (Array.isArray(a) && Array.isArray(b)) return a.concat(b);
  if (isNum(a) && isNum(b)) return a + b;
  if (typeof a === "bigint" && typeof b === "bigint") return norm(a + b);
  return dop("add", "+", a, b);
}
function dsub(a, b) {
  if (typeof a === "number" && typeof b === "number") return exact(a - b, a, b);
  if (isNum(a) && isNum(b)) return a - b;
  if (a instanceof Set && b instanceof Set) return setSub(a, b);
  return dop("sub", "-", a, b);
}
function dmul(a, b) {
  if (typeof a === "number" && typeof b === "number") return exact(a * b, a, b);
  if (isNum(a) && isNum(b)) return a * b;
  if (Array.isArray(a) && Number.isInteger(b)) return reps(a, b);
  if (typeof a === "string" && Number.isInteger(b)) return strRep(a, b);
  if (Array.isArray(b) && Number.isInteger(a)) return reps(b, a);
  if (typeof b === "string" && Number.isInteger(a)) return strRep(b, a);
  return dop("mul", "*", a, b);
}
function dfdiv(a, b) { return isNum(a) && isNum(b) ? (INTS(a, b) ? fdiv(a, b) : ffdiv(a, b)) : dop("floordiv", "//", a, b); }
function dmod(a, b) { return isNum(a) && isNum(b) ? (INTS(a, b) ? mod(a, b) : fmodp(a, b)) : dop("mod", "%", a, b); }
function dneg(a) { return typeof a === "number" ? (a === 0 ? deopt("-0") : -a) : a instanceof PyObj && a.__neg___ ? a.__neg___() : deopt("-"); }
const prim = (x) => typeof x === "number" || typeof x === "boolean" || typeof x === "bigint";
function dlt(a, b) {
  if (prim(a) && prim(b)) return a < b;
  if (a instanceof Set && b instanceof Set) return a.size < b.size && subset(a, b);
  return dcmp(a, b) < 0;
}
function dle(a, b) {
  if (prim(a) && prim(b)) return a <= b;
  if (a instanceof PyObj && a.__le___) return truth(a.__le___(b));
  if (a instanceof PyObj && !a.$order) deopt("an order of two values");
  if (a instanceof Set && b instanceof Set) return subset(a, b);
  return dcmp(a, b) <= 0;
}
const dgt = (a, b) => (a instanceof PyObj && a.__gt___ ? truth(a.__gt___(b)) : dlt(b, a)), dge = (a, b) => (a instanceof PyObj && a.__ge___ ? truth(a.__ge___(b)) : dle(b, a));
function dcmp(a, b) {
  if (prim(a) && prim(b)) return a < b ? -1 : a > b ? 1 : 0;
  if (typeof a === "string" && typeof b === "string") return a < b ? -1 : a > b ? 1 : 0;
  if (Array.isArray(a) && Array.isArray(b)) {
    const n = Math.min(a.length, b.length);
    for (let i = 0; i < n; i++) {
      const x = a[i], y = b[i];
      if (x === y) continue;
      const t = typeof x;
      if (t === typeof y && (t === "number" || t === "string")) return x < y ? -1 : 1;
      if (Array.isArray(x) && Array.isArray(y)) { const c = dcmp(x, y); if (c !== 0) return c; }
      else if (!deq(x, y)) return dcmp(x, y);
    }
    return a.length - b.length;
  }
  if (a instanceof PyObj && a.$arr) return dcmp(a.$arr(), b instanceof PyObj && b.$arr ? b.$arr() : b);
  if (a instanceof PyObj && a.__lt___) return truth(a.__lt___(b)) ? -1 : truth(b.__lt___(a)) ? 1 : 0;
  if (b instanceof PyObj && b.__gt___) return truth(b.__gt___(a)) ? -1 : truth(a.__gt___(b)) ? 1 : 0;
  return deopt("an order of two values");
}
function tlt(a, b) {                  // of tuples, the first items mostly numbers
  const x = a[0], y = b[0];
  return typeof x === "number" && typeof y === "number" && x !== y ? x < y : dcmp(a, b) < 0;
}
const nlt = (a, b) => a < b;
const ncmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
const NUMERIC = new Set(["boolean", "number", "bigint"]);
function deq(a, b) {
  if (a === b) return true;
  const t = typeof a;
  if (t === typeof b && (t === "number" || t === "string")) return false;
  if (t !== "object" || typeof b !== "object" || a === null || b === null)
    return NUMERIC.has(typeof a) && NUMERIC.has(typeof b) ? a == b :
      a instanceof PyObj && a.__eq___ ? truth(a.__eq___(b)) : b instanceof PyObj && b.__eq___ ? truth(b.__eq___(a)) : false;
  if (Array.isArray(a)) {
    if (!Array.isArray(b) || a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i] && !deq(a[i], b[i])) return false;
    return true;
  }
  if (a instanceof Map) {
    if (!(b instanceof Map) || a.size !== b.size) return false;
    if (a.od && b.od) deopt("== of OrderedDicts");
    for (const [k, v] of a) if (!b.has(k) || !deq(v, b.get(k))) return false;
    return true;
  }
  if (a instanceof Set) return b instanceof Set && a.size === b.size && subset(a, b);
  if (a instanceof Deque) return b instanceof Deque && deq([...a], [...b]);
  if (a.__eq___) return truth(a.__eq___(b));
  if (b.__eq___) return truth(b.__eq___(a));
  return false;
}
function truth(x) {
  if (typeof x !== "object" || x === null) return typeof x === "number" ? x !== 0 : Boolean(x);
  if (Array.isArray(x)) return x.length > 0;
  if (x instanceof Map || x instanceof Set) return x.size > 0;
  if (x instanceof Deque) return x.n > 0;
  if (x.__bool___) return truth(x.__bool___());
  if (x.__len___) return x.__len___() > 0;
  return true;
}
function len(x) {
  if (typeof x === "string" || Array.isArray(x)) return x.length;
  if (x instanceof Map || x instanceof Set) return x.size;
  if (x instanceof Deque) return x.n;
  if (x instanceof PyObj && x.$arr) return x.$arr().length;
  return x instanceof PyObj && x.__len___ ? x.__len___() : deopt("len()");
}
function hasIn(c, x) {
  if (Array.isArray(c)) { for (let i = 0; i < c.length; i++) if (c[i] === x || deq(c[i], x)) return true; return false; }
  if (typeof c === "string") return typeof x === "string" ? c.includes(x) : deopt("in");
  if (c instanceof Map || c instanceof Set) return c.has(x);
  if (c instanceof Deque) return hasIn([...c], x);
  if (c instanceof PyObj && c.__contains___) return truth(c.__contains___(x));
  for (const y of it(c)) if (deq(x, y)) return true;
  return false;
}
function inRange(x, a, b, s) { if (s === 0) raise("ValueError", "range() arg 3 must not be zero"); return s > 0 ? x >= a && x < b && (x - a) % s === 0 : x <= a && x > b && (a - x) % -s === 0; }

// ---- keys: tuples as the keys of dicts and sets
function enc(k) {
  if (typeof k !== "object" || k === null) return typeof k === "boolean" ? Number(k) : k;
  if (Array.isArray(k)) return "\x01" + encs(k);
  if (k instanceof FSet) return fkey(k);
  return k instanceof PyObj ? k.$key ? "\x02" + oid(k.constructor) + k.$key() : k.__hash___ || k.__eq___ ? deopt("a key") : k : deopt("a key");
}
function encs(k) {
  let s = "(";
  for (let i = 0; i < k.length; i++) {
    const x = k[i];
    if (typeof x === "number" || typeof x === "bigint") s += x + ",";
    else if (typeof x === "string") s += x.length + ":" + x;
    else if (x === null) s += "N,";
    else if (typeof x === "boolean") s += Number(x) + ",";
    else if (Array.isArray(x)) s += encs(x);
    else if (x instanceof FSet) s += fkey(x);
    else if (x instanceof PyObj && x.$key) s += "k" + oid(x.constructor) + x.$key();
    else if (x instanceof PyObj && !x.__hash___ && !x.__eq___) s += "o" + oid(x) + ",";
    else deopt("a key");
  }
  return s + ")";
}
const fkey = (x) => "\x03{" + [...x].map((v) => encs([v])).sort().join("") + "}";
const oids = new WeakMap();
let noid = 0;
function oid(x) { let n = oids.get(x); if (n === undefined) oids.set(x, n = ++noid); return n; }
class TMap extends Map {              // encoded key -> [key, value]
  constructor(from) { super(); if (from) for (const [k, v] of from) this.set(k, v); }
  key(k) { return enc(k); }
  get(k) { const e = super.get(this.key(k)); return e === undefined ? undefined : e[1]; }
  has(k) { return super.has(this.key(k)); }
  set(k, v) { const c = this.key(k), e = super.get(c); if (e === undefined) super.set(c, [k, v]); else e[1] = v; return this; }
  delete(k) { return super.delete(this.key(k)); }
  *keys() { for (const e of super.values()) yield e[0]; }
  *values() { for (const e of super.values()) yield e[1]; }
  entries() { return super.values(); }
  [Symbol.iterator]() { return super.values(); }
}
class TSet extends Set {
  constructor(from) { super(); this.m = new Map(); if (from) for (const k of from) this.add(k); }
  key(k) { return enc(k); }
  has(k) { return this.m.has(this.key(k)); }
  add(k) { const c = this.key(k); if (!this.m.has(c)) this.m.set(c, k); return this; }
  delete(k) { return this.m.delete(this.key(k)); }
  clear() { this.m.clear(); }
  get size() { return this.m.size; }
  keys() { return this.m.values(); }
  values() { return this.m.values(); }
  [Symbol.iterator]() { return this.m.values(); }
}
// keys that are all pairs (or triples) of small ints: one number
const P2 = (k) => { const a = k[0], b = k[1]; return (a | 0) === a && (b | 0) === b && a >= 0 && b >= 0 && a < 32768 && b < 32768 && k.length === 2 ? a * 32768 + b : enc(k); };
const P3 = (k) => { const a = k[0], b = k[1], c = k[2]; return (a | 0) === a && (b | 0) === b && (c | 0) === c && a >= 0 && b >= 0 && c >= 0 && a < 1024 && b < 1024 && c < 1024 && k.length === 3 ? a * 1048576 + b * 1024 + c : enc(k); };
class TMap2 extends TMap { key(k) { return P2(k); } }
class TMap3 extends TMap { key(k) { return P3(k); } }
class TSet2 extends TSet { key(k) { return P2(k); } }
class TSet3 extends TSet { key(k) { return P3(k); } }
class FSet extends TSet {}

// A set of ints, or of tuples of ints, that is read in the order it has in CPython: the same hash table (Objects/setobject.c).
let HL = 0, HH = 0;                   // the two halves of a hash
function mul64(al, ah, bl, bh) {
  const a0 = al & 0xffff, a1 = al >>> 16, b0 = bl & 0xffff, b1 = bl >>> 16;
  const t = a0 * b0, u = a1 * b0 + (t >>> 16), v = a0 * b1 + (u & 0xffff);
  HH = (a1 * b1 + (u >>> 16) + (v >>> 16) + Math.imul(al, bh) + Math.imul(ah, bl)) | 0;
  HL = Math.imul(al, bl);
}
function hash(k) {
  if (typeof k === "number") {
    if ((k | 0) === k) { if (k === -1) k = -2; HL = k; HH = k < 0 ? -1 : 0; return; }
    if (!Number.isSafeInteger(k)) deopt("a hash");
    const h = Math.floor(k / 4294967296);
    HL = (k - h * 4294967296) | 0; HH = h | 0;
  } else if (typeof k === "boolean") { HL = k ? 1 : 0; HH = 0; }
  else if (Array.isArray(k)) {
    let al = 0x165667c5, ah = 0x27d4eb2f;
    for (let i = 0; i < k.length; i++) {
      hash(k[i]);
      mul64(HL, HH, 0x27d4eb4f, 0xc2b2ae3d);
      const l = (al >>> 0) + (HL >>> 0), h = (ah + HH + (l > 4294967295 ? 1 : 0)) | 0;
      mul64((l << 31) | (h >>> 1), (h << 31) | ((l | 0) >>> 1), 0x85ebca87, 0x9e3779b1);
      al = HL; ah = HH;
    }
    const l = (al >>> 0) + ((k.length ^ 0x165667c5 ^ 3527539) >>> 0);
    HH = (ah + 0x27d4eb2f + (l > 4294967295 ? 1 : 0)) | 0; HL = l | 0;
    if (HL === -1 && HH === -1) { HL = 1546275796; HH = 0; }
  } else deopt("a hash");
}
const GONE = Symbol("gone");
const same = (a, b) => a === b || (typeof a === "object" ? deq(a, b) : typeof b !== "object" && a == b);
class OSet extends Set {
  constructor(from) { super(); this.finger = 0; this.clear(); if (from) this.join(from); }
  clear() { this.mask = 7; this.fill = this.used = 0; this.t = new Array(8).fill(undefined); this.l = new Int32Array(8); this.h = new Int32Array(8); }
  get size() { return this.used; }
  place(k) {                          // where it is, or else -1 - the place where it would go
    const lo = HL, hi = HH, t = this.t, mask = this.mask;
    let i = lo & mask, pl = lo, ph = hi, free = -1;
    for (;;) {
      let n = i + 9 <= mask ? 9 : 0, j = i;
      do {
        const x = t[j];
        if (x === undefined) return -1 - (free < 0 ? j : free);
        if (x === GONE) free = j;
        else if (this.l[j] === lo && this.h[j] === hi && same(x, k)) return j;
        j++;
      } while (n-- > 0);
      pl = (pl >>> 5) | (ph << 27); ph >>>= 5;
      i = (Math.imul(i, 5) + 1 + pl) & mask;
    }
  }
  has(k) { hash(k); return this.place(k) >= 0; }
  add(k) { hash(k); this.put(k); return this; }
  put(k) {
    let j = this.place(k);
    if (j >= 0) return;
    j = -1 - j;
    const again = this.t[j] === GONE;
    this.t[j] = k; this.l[j] = HL; this.h[j] = HH;
    this.used++;
    if (again) return;
    this.fill++;
    if (this.fill * 5 >= this.mask * 3) this.resize(this.used > 50000 ? this.used * 2 : this.used * 4);
  }
  clean(k, lo, hi) {                  // it is not in the table, and nothing was removed from that
    const t = this.t, mask = this.mask;
    let i = lo & mask, pl = lo, ph = hi;
    for (;;) {
      let n = i + 9 <= mask ? 9 : 0, j = i;
      do { if (t[j] === undefined) { t[j] = k; this.l[j] = lo; this.h[j] = hi; return; } j++; } while (n-- > 0);
      pl = (pl >>> 5) | (ph << 27); ph >>>= 5;
      i = (Math.imul(i, 5) + 1 + pl) & mask;
    }
  }
  resize(least) {
    let n = 8;
    while (n <= least) n *= 2;
    const { t, l, h } = this;
    if (n === 8 && t.length === 8 && this.fill === this.used) return;
    this.mask = n - 1; this.t = new Array(n).fill(undefined); this.l = new Int32Array(n); this.h = new Int32Array(n);
    for (let j = 0; j < t.length; j++) if (t[j] !== undefined && t[j] !== GONE) this.clean(t[j], l[j], h[j]);
    this.fill = this.used;
  }
  delete(k) {
    hash(k);
    const j = this.place(k);
    if (j < 0) return false;
    this.t[j] = GONE;
    this.used--;
    return true;
  }
  shift() {                           // s.pop()
    if (!this.used) raise("KeyError", "pop from an empty set");
    let j = this.finger & this.mask;
    while (this.t[j] === undefined || this.t[j] === GONE) j = j === this.mask ? 0 : j + 1;
    const k = this.t[j];
    this.t[j] = GONE;
    this.used--;
    this.finger = j + 1;
    return k;
  }
  join(o) {                           // all of `o` as well
    if (o === this) return this;
    if (o instanceof Map && !o.cnt && !o.df && !o.od) {
      if ((this.fill + o.size) * 5 >= this.mask * 3) this.resize((this.used + o.size) * 2);
      for (const k of o.keys()) this.add(k);
    } else if (o instanceof OSet) {
      if (o.used === 0) return this;
      if ((this.fill + o.used) * 5 >= this.mask * 3) this.resize((this.used + o.used) * 2);
      const { t, l, h } = o;
      if (this.fill === 0 && this.mask === o.mask && o.fill === o.used) { this.t = t.slice(); this.l = l.slice(); this.h = h.slice(); this.fill = this.used = o.used; return this; }
      const none = this.fill === 0;
      if (none) this.fill = this.used = o.used;
      for (let j = 0; j < t.length; j++) {
        const k = t[j];
        if (k === undefined || k === GONE) continue;
        if (none) this.clean(k, l[j], h[j]); else { HL = l[j]; HH = h[j]; this.put(k); }
      }
    } else if (o instanceof Set && o.size > 1 && [...o].some((x) => typeof x !== "string")) deopt("the order of a set");
    else for (const k of it(o)) this.add(k);
    return this;
  }
  and(o) {
    const out = new OSet();
    let a = this;
    if (o instanceof OSet) { if (o === a) return new OSet(a); if (o.used > a.used) [a, o] = [o, a]; }
    for (const k of it(o)) if (a.has(k)) out.add(k);
    return out;
  }
  cut(o) {
    if (o === this) { this.clear(); return this; }
    for (const k of it(o)) this.delete(k);
    if (this.fill - this.used > this.mask / 4) this.resize(this.used > 50000 ? this.used * 2 : this.used * 4);
    return this;
  }
  minus(o) {
    if (!(o instanceof Set || o instanceof Map) || this.used >> 2 > o.size) return new OSet(this).cut(o);
    const out = new OSet();
    for (const k of this) if (!o.has(k)) out.add(k);
    return out;
  }
  xor(o) {
    const out = new OSet(o);
    for (const k of this) if (!out.delete(k)) out.add(k);
    return out;
  }
  become(o) { for (const f of ["mask", "fill", "used", "t", "l", "h"]) this[f] = o[f]; return this; }
  *[Symbol.iterator]() {
    const t = this.t, n = this.used;
    for (let j = 0; j < t.length; j++) {
      const k = t[j];
      if (k === undefined || k === GONE) continue;
      yield k;
      if (this.used !== n) deopt("a set that changes while it is read");
    }
  }
  keys() { return this[Symbol.iterator](); }
  values() { return this[Symbol.iterator](); }
}
// keys that should be texts or numbers, as far as the program can be followed
const atom = (k) => (typeof k === "object" && k !== null ? deopt("a key") : k);
class PMap extends Map {
  get(k) { return super.get(atom(k)); }
  has(k) { return super.has(atom(k)); }
  set(k, v) { return super.set(atom(k), v); }
  delete(k) { return super.delete(atom(k)); }
}
class PSet extends Set {
  has(k) { return super.has(atom(k)); }
  add(k) { return super.add(atom(k)); }
  delete(k) { return super.delete(atom(k)); }
}
// a value that should be of this kind
function istr(x) {                    // a longer one is a ValueError in Python
  if (typeof x === "number") return String(x);
  const s = String(x);
  return s.length > 4300 ? deopt("a very long int as text") : s;
}
const isN = (x) => typeof x === "number" || typeof x === "bigint";
const addI = (a, b) => (isN(a) && isN(b) ? add(a, b) : dadd(a, b)), subI = (a, b) => (isN(a) && isN(b) ? sub(a, b) : dsub(a, b)),
  mulI = (a, b) => (isN(a) && isN(b) ? mul(a, b) : dmul(a, b)), fdivI = (a, b) => (isN(a) && isN(b) ? fdiv(a, b) : dfdiv(a, b)),
  modI = (a, b) => (isN(a) && isN(b) ? mod(a, b) : dmod(a, b)), ipowdI = (a, b) => (isN(a) && isN(b) ? ipowd(a, b) : powm(a, b));
const notStr = (x) => (typeof x === "string" ? deopt("a kind") : x);
const isList = (x) => (Array.isArray(x) ? x : deopt("a kind"));
const isStr = (x) => (typeof x === "string" ? x : deopt("a kind"));
const isDict = (x) => (x instanceof Map ? x : deopt("a kind"));
const isSet = (x) => (x instanceof Set ? x : deopt("a kind"));
const isDeque = (x) => (x instanceof Deque ? x : deopt("a kind"));
const isInst = (x) => (x instanceof PyObj ? x : deopt("a kind"));
const like = (x) => x.constructor;

function missing(k) { const e = new E.KeyError(); e.args_ = [k]; if (typeof k !== "string") e.sys = true; throw e; }
function bitCount(n) {
  if (typeof n === "number" && n >= 0 && n <= 0x7fffffff) {
    n -= (n >>> 1) & 0x55555555;
    n = (n & 0x33333333) + ((n >>> 2) & 0x33333333);
    return Math.imul((n + (n >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
  }
  let k = 0;
  for (const c of (n < 0 ? neg(n) : n).toString(2)) if (c === "1") k++;
  return k;
}
function dkey(d, k) {                 // d[k]
  const v = d.get(k);
  if (v !== undefined) return v;
  if (d.df) { const x = d.df(); d.set(k, x); return x; }
  return d.cnt ? 0 : missing(k);
}
function dd(f, d, n) { if (n) f.$n = n; d.df = f; return d; }
function od(d) { d.od = true; return d; }
function counter(d, xs) { d.cnt = true; if (xs) count(d, xs); return d; }
function count(d, xs) { if (xs instanceof Map) for (const [k, v] of xs) d.set(k, (d.get(k) ?? 0) + v); else for (const x of it(xs)) d.set(x, (d.get(x) ?? 0) + 1); }
function mostCommon(d, n) { const e = items(d).sort((a, b) => ncmp(b[1], a[1])); return n === undefined || n === null ? e : e.slice(0, Math.max(0, n)); }
function dget(d, k, v) { const x = d.get(k); return x === undefined ? v : x; }
function setdefault(d, k, v) { const x = d.get(k); if (x !== undefined) return x; d.set(k, v); return v; }
function dpop(d, k, v) {
  const x = d.get(k);
  if (x !== undefined) { d.delete(k); return x; }
  return v !== undefined ? v : missing(k);
}
function ddel(d, k) { if (!d.delete(k)) missing(k); }
function popitem(d, last) {
  if (!d.size) raise("KeyError");
  let e;
  if (last) for (const x of d) e = x; else e = d.entries().next().value;
  e = [e[0], e[1]];
  d.delete(e[0]);
  return e;
}
function toEnd(d, k, last) {
  const v = d.get(k);
  if (v === undefined) missing(k);
  d.delete(k);
  if (last) { d.set(k, v); return; }
  const r = items(d);
  d.clear();
  d.set(k, v);
  for (const [a, b] of r) d.set(a, b);
}
function dupdate(d, x) { if (x instanceof Map) for (const [k, v] of x) d.set(k, v); else for (const p of it(x)) { const [k, v] = unpackN(p, 2); d.set(k, v); } return d; }
function dzips(d, a, b, ...more) {     // dict(zip(a, b))
  if (more.length || !(Array.isArray(a) || typeof a === "string") || !(Array.isArray(b) || typeof b === "string")) return dupdate(d, zips(a, b, ...more));
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) d.set(a[i], b[i]);
  return d;
}
function dcopy(d) { const o = new (like(d))(); for (const [k, v] of d) o.set(k, v); if (d.df) o.df = d.df; if (d.cnt) o.cnt = true; if (d.od) o.od = true; return o; }
const items = (d) => Array.from(d, (p) => [p[0], p[1]]);
const changed = () => deopt("a dict or set that changes while it is read");
function* during(d, xs) { const n = d.size; for (const k of xs) { yield k; if (d.size !== n) changed(); } }

function subset(a, b) { if (a.size > b.size) return false; for (const x of a) if (!b.has(x)) return false; return true; }
const asSet = (a, b) => (b instanceof Set || b instanceof Map ? b : new (like(a))(it(b)));
function setSub(a, b) { if (a instanceof OSet) return a.minus(b); const o = new (like(a))(), h = asSet(a, b); for (const x of a) if (!h.has(x)) o.add(x); return o; }
function setAnd(a, b) { if (a instanceof OSet) return a.and(b); const o = new (like(a))(), h = asSet(a, b); for (const x of a) if (h.has(x)) o.add(x); return o; }
function setOr(a, b) { if (a instanceof OSet) return a === b ? new OSet(a) : new OSet(a).join(b); const o = new (like(a))(a); for (const x of it(b)) o.add(x); return o; }
function setXor(a, b) { if (a instanceof OSet) return a.xor(b); const o = new (like(a))(); b = asSet(a, b); for (const x of a) if (!b.has(x)) o.add(x); for (const x of b) if (!a.has(x)) o.add(x); return o; }
function setAdd(a, b) { if (a instanceof OSet) return a.join(b); if (a !== b) for (const x of it(b)) a.add(x); return a; }
function setDel(a, x) { if (!a.delete(x)) missing(x); }
function setPop(a) { if (a instanceof OSet) return a.shift(); for (const x of a) { a.delete(x); return x; } return raise("KeyError"); }
function setCut(a, b) { if (a instanceof OSet) return a.cut(b); for (const x of [...it(b)]) a.delete(x); return a; }
function setKeep(a, b) { if (a instanceof OSet) return a.become(a.and(b)); const h = asSet(a, b); for (const x of [...a]) if (!h.has(x)) a.delete(x); return a; }

// ---- lists
function pat(o, i) {                  // o[i], where the quick way did not do
  if (Array.isArray(o) || typeof o === "string") {
    const n = o.length;
    if (typeof i === "boolean") i = Number(i);
    if (typeof i !== "number" || !Number.isInteger(i)) deopt("an index");
    if (i < 0) i += n;
    if (!(i >= 0 && i < n)) raise("IndexError", typeof o === "string" ? "string index out of range" : "list index out of range");
    const v = o[i];
    return v === undefined ? deopt("an index") : v;
  }
  if (o instanceof Map) return dkey(o, i);
  if (o instanceof Deque) return o.at(i);
  if (o instanceof PyObj && o.$arr) return pat(o.$arr(), i);
  return o instanceof PyObj && o.__getitem___ ? o.__getitem___(i) : deopt("an index");
}
function put(o, k, v) {
  if (Array.isArray(o)) {
    if (typeof k !== "number") deopt("an index");
    const n = o.length;
    if (k < 0) k += n;
    if (!(k >= 0 && k < n)) raise("IndexError", "list assignment index out of range");
    o[k] = v;
  } else if (o instanceof Map) o.set(k, v);
  else if (o instanceof Deque) o.put(k, v);
  else if (o instanceof PyObj && o.__setitem___) o.__setitem___(k, v);
  else deopt("an index");
}
function del(o, k) {
  if (Array.isArray(o)) { if (k < 0) k += o.length; if (!(k >= 0 && k < o.length)) raise("IndexError", "list assignment index out of range"); o.splice(k, 1); }
  else if (o instanceof Map) ddel(o, k);
  else if (o instanceof PyObj && o.__delitem___) o.__delitem___(k);
  else deopt("del");
}
function bounds(n, a, b, s) {
  const c = (i, d, lo, hi) => (i === null ? d : Math.min(hi, i < 0 ? Math.max(lo, i + n) : i));
  return s > 0 ? [c(a, 0, 0, n), c(b, n, 0, n)] : [c(a, n - 1, -1, n - 1), c(b, -1, -1, n - 1)];
}
function slice(xs, a, b, s) {
  if (typeof xs !== "string" && !Array.isArray(xs)) deopt("a slice");
  if (s === 1) return xs.slice(a === null ? 0 : a, b === null ? xs.length : b);
  if (s === 0) raise("ValueError", "slice step cannot be zero");
  if (s === -1 && a === null && b === null && xs.length < 100 && typeof xs === "string") { let o = ""; for (let i = xs.length - 1; i >= 0; i--) o += xs[i]; return o; }
  const [lo, hi] = bounds(xs.length, a, b, s), o = [];
  if (s > 0) for (let i = lo; i < hi; i += s) o.push(xs[i]); else for (let i = lo; i > hi; i += s) o.push(xs[i]);
  return typeof xs === "string" ? o.join("") : o;
}
function putSlice(xs, a, b, s, v) {
  if (!Array.isArray(xs)) deopt("a slice");
  const [lo, hi] = bounds(xs.length, a, b, s);
  v = [...it(v)];
  if (s === 1) {
    if (v.length < 10000) { xs.splice(lo, Math.max(0, hi - lo), ...v); return; }
    const t = xs.slice(Math.max(lo, hi));
    xs.length = lo;
    for (const x of v) xs.push(x);
    for (const x of t) xs.push(x);
    return;
  }
  const n = rangeLen(lo, hi, s);
  if (n !== v.length) raise("ValueError");
  for (let i = lo, k = 0; k < n; i += s) xs[i] = v[k++];
}
function delSlice(xs, a, b, s) {
  if (!Array.isArray(xs)) deopt("del");
  let [lo, hi] = bounds(xs.length, a, b, s);
  if (s === 1) { if (hi > lo) xs.splice(lo, hi - lo); return; }
  const gone = new Set(rangeList(lo, hi, s)), keep = xs.filter((_, i) => !gone.has(i));
  xs.length = 0;
  for (const x of keep) xs.push(x);
}
function reps(xs, n) {
  n = Number(n);
  if (xs.length === 1) { const x = xs[0], o = []; if (n > 5000000) return new Array(n).fill(x); for (let i = 0; i < n; i++) o.push(x); return o; }
  const o = [];
  for (let k = 0; k < n; k++) for (let i = 0; i < xs.length; i++) o.push(xs[i]);
  return o;
}
function lpop(xs, i) {
  if (xs.length === 0) raise("IndexError", "pop from empty list");
  if (i < 0) i += xs.length;
  if (!(i >= 0 && i < xs.length)) raise("IndexError", "pop index out of range");
  if (i === xs.length - 1) return xs.pop();
  return i === 0 ? xs.shift() : xs.splice(i, 1)[0];
}
function pop(xs) { return xs.length ? xs.pop() : raise("IndexError", "pop from empty list"); }
function lremove(xs, x) { for (let i = 0; i < xs.length; i++) if (xs[i] === x || deq(xs[i], x)) { xs.splice(i, 1); return null; } return raise("ValueError", "list.remove(x): x not in list"); }
function lindex(xs, x, a, b) {
  const n = xs.length;
  a = a === undefined ? 0 : a < 0 ? Math.max(0, a + n) : a;
  b = b === undefined ? n : b < 0 ? b + n : Math.min(n, b);
  for (let i = a; i < b; i++) if (xs[i] === x || deq(xs[i], x)) return i;
  return raise("ValueError");
}
function lcount(xs, x) { let n = 0; for (const y of xs) if (y === x || deq(x, y)) n++; return n; }
function linsert(xs, i, x) { const n = xs.length; if (i < 0) i = Math.max(0, i + n); if (i === 0) xs.unshift(x); else xs.splice(Math.min(i, n), 0, x); }
function lextend(xs, ys) { if (Array.isArray(ys)) for (let i = 0, n = ys.length; i < n; i++) xs.push(ys[i]); else for (const y of it(ys)) xs.push(y); return xs; }
function limul(xs, n) { const k = xs.length; if (!(n > 0)) xs.length = 0; for (n--; n > 0; n--) for (let i = 0; i < k; i++) xs.push(xs[i]); return xs; }
function iadd(a, b) { return Array.isArray(a) ? lextend(a, b) : a instanceof PyObj && a.__iadd___ ? a.__iadd___(b) : dadd(a, b); }
function sorter(ks) {                 // how to order these
  let num = true, st = true;
  for (let i = 0; i < ks.length; i++) { const k = ks[i]; if (typeof k !== "number") num = false; if (typeof k !== "string") st = false; if (!num && !st) return dcmp; }
  return ncmp;
}
function columns(ks) {                // tuples that are alike: the first items of all, the second items, ...; null if they are not
  if (!Array.isArray(ks[0])) return null;
  const m = ks[0].length, n = ks.length, out = [];
  for (let i = 1; i < n; i++) if (!Array.isArray(ks[i]) || ks[i].length !== m) return null;
  for (let j = 0; j < m; j++) {
    const t = typeof ks[0][j], c = new Array(n);
    for (let i = 0; i < n; i++) c[i] = ks[i][j];
    if (t === "object") { const more = columns(c); if (more === null) return null; out.push(...more); continue; }
    if (t !== "number" && t !== "string") return null;
    for (let i = 0; i < n; i++) if (typeof c[i] !== t || c[i] !== c[i]) return null;
    out.push(t === "number" ? Float64Array.from(c) : c);
  }
  return out.length ? out : null;
}
function ordered(cols, n, lo, hi) {   // where each of them goes
  const at = new Array(n), [c, d] = cols, k = cols.length;
  for (let i = 0; i < n; i++) at[i] = i;
  if (k === 1) return at.sort((a, b) => { const x = c[a], y = c[b]; return x < y ? lo : x > y ? hi : 0; });
  return at.sort((a, b) => {
    const x = c[a], y = c[b];
    if (x !== y) return x < y ? lo : hi;
    const z = d[a], w = d[b];
    if (z !== w) return z < w ? lo : hi;
    for (let j = 2; j < k; j++) { const p = cols[j][a], q = cols[j][b]; if (p !== q) return p < q ? lo : hi; }
    return 0;
  });
}
function sortp(xs, key, rev) {        // in place, and stable
  if (xs.length > 100) {
    const ks = key === null ? xs : xs.map((x) => key(x)), cols = columns(ks);
    if (cols !== null) { const at = ordered(cols, xs.length, rev ? 1 : -1, rev ? -1 : 1), old = xs.slice(); for (let i = 0; i < at.length; i++) xs[i] = old[at[i]]; return xs; }
    return sortBy(xs, key === null ? null : ks, rev);
  }
  return sortBy(xs, key === null ? null : xs.map((x) => key(x)), rev);
}
function sortBy(xs, ks, rev) {
  if (ks === null) { const c = sorter(xs); xs.sort(rev ? (a, b) => c(b, a) : c); return xs; }
  const c = sorter(ks), ps = ks.map((k, i) => [k, xs[i]]);
  ps.sort(rev ? (a, b) => c(b[0], a[0]) : (a, b) => c(a[0], b[0]));
  for (let i = 0; i < ps.length; i++) xs[i] = ps[i][1];
  return xs;
}
function sortCmp(xs, f, rev) { xs.sort(rev ? (a, b) => f(b, a) : f); return xs; }
function most(xs, key, sign_, dflt) {
  let m, k, first = true;
  for (const x of it(xs)) {
    const c = key === null ? x : key(x);
    if (first) { m = x; k = c; first = false; } else if (sign_ > 0 ? dgt(c, k) : dlt(c, k)) { m = x; k = c; }
  }
  return first ? (dflt === undefined ? raise("ValueError", `${sign_ > 0 ? "max" : "min"}() iterable argument is empty`) : dflt) : m;
}
const maxn = (a, b) => (b > a ? b : a), minn = (a, b) => (b < a ? b : a);
const maxd = (a, b) => (dgt(b, a) ? b : a), mind = (a, b) => (dlt(b, a) ? b : a);
function unpackN(x, n) {
  const xs = Array.isArray(x) || typeof x === "string" ? x : [...it(x)];
  if (xs.length !== n) raise("ValueError", xs.length < n ? `not enough values to unpack (expected ${n}, got ${xs.length})` : undefined);
  return xs;
}
function unpackStar(x, n) { const xs = Array.isArray(x) || typeof x === "string" ? x : [...it(x)]; if (xs.length < n) raise("ValueError"); return xs; }
function reversed(x) { return Array.isArray(x) ? x.slice().reverse() : typeof x === "string" ? x.split("").reverse() : x instanceof Deque || x instanceof Map ? [...it(x)].reverse() : deopt("reversed()"); }

function* revList(x) { for (let i = x.length - 1; i >= 0 && i < x.length; i--) yield x[i]; }
function revIter(x) { return Array.isArray(x) ? revList(x) : reversed(x)[Symbol.iterator](); }

class Deque {
  constructor(xs, max) { this.a = new Array(16).fill(null); this.h = 0; this.n = 0; this.max = max ?? Infinity; if (xs) for (const x of it(xs)) this.push(x); }
  grow() { const m = this.a.length - 1, b = this.a.slice(this.h).concat(this.a.slice(0, this.h)); for (let i = 0; i <= m; i++) b.push(null); this.a = b; this.h = 0; }
  push(x) { if (this.n >= this.max) { if (this.max === 0) return; this.shift(); } if (this.n === this.a.length) this.grow(); this.a[(this.h + this.n++) & (this.a.length - 1)] = x; }
  unshift(x) { if (this.n >= this.max) { if (this.max === 0) return; this.pop(); } if (this.n === this.a.length) this.grow(); this.h = (this.h - 1) & (this.a.length - 1); this.a[this.h] = x; this.n++; }
  shift() { if (!this.n) raise("IndexError", "pop from an empty deque"); const x = this.a[this.h]; this.a[this.h] = null; this.h = (this.h + 1) & (this.a.length - 1); this.n--; return x; }
  pop() { if (!this.n) raise("IndexError", "pop from an empty deque"); const i = (this.h + --this.n) & (this.a.length - 1), x = this.a[i]; this.a[i] = null; return x; }
  at(i) { if (i < 0) i += this.n; if (!(i >= 0 && i < this.n)) raise("IndexError", "deque index out of range"); return this.a[(this.h + i) & (this.a.length - 1)]; }
  put(i, v) { if (i < 0) i += this.n; if (!(i >= 0 && i < this.n)) raise("IndexError", "deque index out of range"); this.a[(this.h + i) & (this.a.length - 1)] = v; }
  clear() { this.a = new Array(16).fill(null); this.h = this.n = 0; }
  rotate(k) { if (this.n) { k = mod(k, this.n); while (k-- > 0) this.unshift(this.pop()); } }
  *[Symbol.iterator]() { const n = this.n; for (let i = 0; i < n; i++) { yield this.a[(this.h + i) & (this.a.length - 1)]; if (this.n !== n) changed(); } }
}
function dqExtend(d, xs, left) { for (const x of Array.isArray(xs) ? xs : [...it(xs)]) if (left) d.unshift(x); else d.push(x); }
function heappush(h, x, lt) {
  let i = h.length;
  h.push(x);
  while (i > 0) { const p = (i - 1) >> 1, y = h[p]; if (!lt(x, y)) break; h[i] = y; i = p; }
  h[i] = x;
}
function siftup(h, i, lt) {
  const n = h.length, start = i, x = h[i];
  let c = 2 * i + 1;
  while (c < n) { const r = c + 1; if (r < n && !lt(h[c], h[r])) c = r; h[i] = h[c]; i = c; c = 2 * i + 1; }
  while (i > start) { const p = (i - 1) >> 1, y = h[p]; if (!lt(x, y)) break; h[i] = y; i = p; }
  h[i] = x;
}
function heappop(h, lt) {
  if (!h.length) raise("IndexError", "index out of range");
  const last = h.pop();
  if (!h.length) return last;
  const r = h[0];
  h[0] = last;
  siftup(h, 0, lt);
  return r;
}
function heapify(h, lt) { for (let i = (h.length >> 1) - 1; i >= 0; i--) siftup(h, i, lt); }
function heapreplace(h, x, lt) { if (!h.length) raise("IndexError", "index out of range"); const r = h[0]; h[0] = x; siftup(h, 0, lt); return r; }
function heappushpop(h, x, lt) { if (h.length && lt(h[0], x)) { const r = h[0]; h[0] = x; siftup(h, 0, lt); return r; } return x; }
function bisectl(xs, x, lo, hi) { lo = lo ?? 0; hi = hi ?? xs.length; while (lo < hi) { const m = (lo + hi) >> 1; if (dlt(xs[m], x)) lo = m + 1; else hi = m; } return lo; }
function bisectr(xs, x, lo, hi) { lo = lo ?? 0; hi = hi ?? xs.length; while (lo < hi) { const m = (lo + hi) >> 1; if (dlt(x, xs[m])) hi = m; else lo = m + 1; } return lo; }

function linsort(xs, x, left) { linsert(xs, left ? bisectl(xs, x) : bisectr(xs, x), x); return null; }

// ---- iterators
function it(x) {                      // something JS can loop over
  if (Array.isArray(x) || typeof x === "string") return x;
  if (x === null || typeof x !== "object") deopt("a loop over it");
  if (x instanceof Map) return x.keys();
  if (x instanceof Set || x instanceof Deque) return x;
  if (x.$arr) return x.$arr();
  if (x instanceof PyObj) return x.__iter___ ? it2(x.__iter___()) : deopt("a loop over it");
  return x[Symbol.iterator] ? x : deopt("a loop over it");
}
function it2(i) {
  if (!(i instanceof PyObj)) return it(i);
  if (!i.__next___) deopt("a loop over it");
  return (function* () {
    for (;;) {
      let v;
      try { v = i.__next___(); } catch (e) { if (e instanceof E.StopIteration) return; throw e; }
      yield v;
    }
  })();
}
function iter(x) { return x instanceof PyObj ? it2(x.__iter___()) : it(x)[Symbol.iterator](); }
function next(i, d) {
  if (i instanceof PyObj) { try { return i.__next___(); } catch (e) { if (d !== undefined && e instanceof E.StopIteration) return d; throw e; } }
  if (i === null || typeof i.next !== "function") deopt("next()");
  const r = i.next();
  return r.done ? (d === undefined ? raise("StopIteration") : d) : r.value;
}
const list = (x) => (Array.isArray(x) ? x.slice() : Array.from(it(x)));
const arr = (x) => (Array.isArray(x) ? x : Array.from(it(x)));        // to read only
function rangeList(a, b, s) { if (s === 0) raise("ValueError"); const o = []; if (s > 0) for (let i = a; i < b; i += s) o.push(i); else for (let i = a; i > b; i += s) o.push(i); return o; }
function rangeLen(a, b, s) { return s > 0 ? Math.max(0, Math.ceil((b - a) / s)) : Math.max(0, Math.ceil((a - b) / -s)); }
function* enumerate(x, k) { for (const v of it(x)) yield [k++, v]; }
class Zip {                           // zip() of lists
  constructor(xs) { this.xs = xs; this.i = 0; }
  [Symbol.iterator]() { return this; }
  next() {
    const xs = this.xs, n = xs.length, i = this.i++, o = [];
    for (let j = 0; j < n; j++) {
      const x = xs[j];
      if (i >= x.length) { this.xs = [[]]; return { done: true, value: undefined }; }
      o.push(x[i]);
    }
    return { done: false, value: o };
  }
}
function zips(...xs) { return xs.length && xs.every(Array.isArray) ? new Zip(xs) : zipg(...xs); }
function* zipg(...xs) {
  const its = xs.map((x) => it(x)[Symbol.iterator]());
  if (!its.length) return;
  for (;;) { const o = []; for (const i of its) { const r = i.next(); if (r.done) return; o.push(r.value); } yield o; }
}
function* zipLong(fill_, ...xs) { const ls = xs.map(arr), n = Math.max(...ls.map((l) => l.length)); for (let i = 0; i < n; i++) yield ls.map((l) => (i < l.length ? l[i] : fill_)); }
function* mapf(f, ...xs) { if (xs.length === 1) for (const x of it(xs[0])) yield f(x); else for (const t of zips(...xs)) yield f(...t); }
function* filterf(f, x) { for (const v of it(x)) if (truth(f === null ? v : f(v))) yield v; }
function* chain(...xs) { for (const x of xs) yield* it(x); }
function* chains(xs) { for (const x of it(xs)) yield* it(x); }
function* countFrom(a, s) { for (;;) { yield a; a = a + s; } }
function* cycle(x) { const o = arr(x); if (!o.length) return; for (;;) yield* o; }
function* islice(x, a, b, s) { let i = 0; if (b !== null && b <= a) return; for (const v of it(x)) { if (i >= a && (i - a) % s === 0) yield v; i++; if (b !== null && i >= b) return; } }
function* accumulate(x, f, init) { let t, first = true; if (init !== undefined) { t = init; first = false; yield t; } for (const v of it(x)) { t = first ? v : f(t, v); first = false; yield t; } }
function* product(...xs) {
  const ls = xs.map(arr), n = ls.length, ix = new Array(n).fill(0);
  if (ls.some((l) => !l.length)) return;
  for (;;) { yield ls.map((l, i) => l[ix[i]]); let i = n - 1; while (i >= 0 && ++ix[i] === ls[i].length) ix[i--] = 0; if (i < 0) return; }
}
function* combinations(x, r) {
  const p = arr(x), n = p.length;
  if (r > n) return;
  if (r === 2) { for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) yield [p[i], p[j]]; return; }
  const ix = rangeList(0, r, 1);
  for (;;) { yield ix.map((i) => p[i]); let i = r - 1; while (i >= 0 && ix[i] === i + n - r) i--; if (i < 0) return; ix[i]++; for (let j = i + 1; j < r; j++) ix[j] = ix[j - 1] + 1; }
}
function* combinationsR(x, r) { const p = arr(x), n = p.length; if (!n && r) return; const ix = new Array(r).fill(0); for (;;) { yield ix.map((i) => p[i]); let i = r - 1; while (i >= 0 && ix[i] === n - 1) i--; if (i < 0) return; ix.fill(ix[i] + 1, i); } }
function* permutations(x, r) {
  const p = arr(x), n = p.length;
  r = r ?? n;
  if (r > n) return;
  const ix = rangeList(0, n, 1), cy = rangeList(n, n - r, -1);
  yield ix.slice(0, r).map((i) => p[i]);
  for (;;) {
    let i = r - 1;
    for (; i >= 0; i--) {
      if (--cy[i] === 0) { const t = ix[i]; ix.splice(i, 1); ix.push(t); cy[i] = n - i; }
      else { const j = n - cy[i], t = ix[i]; ix[i] = ix[j]; ix[j] = t; yield ix.slice(0, r).map((q) => p[q]); break; }
    }
    if (i < 0) return;
  }
}
function* groupby(x, key) { let cur, k, first = true; for (const v of it(x)) { const c = key === null ? v : key(v); if (first || !deq(c, k)) { if (!first) yield [k, cur]; cur = []; k = c; first = false; } cur.push(v); } if (!first) yield [k, cur]; }
function* pairwise(x) { let p, first = true; for (const v of it(x)) { if (!first) yield [p, v]; p = v; first = false; } }
function* takewhile(f, x) { for (const v of it(x)) { if (!truth(f(v))) return; yield v; } }
function* dropwhile(f, x) { let on = false; for (const v of it(x)) { if (!on && truth(f(v))) continue; on = true; yield v; } }
function* repeatn(x, n) { for (let i = 0; n === undefined || i < n; i++) yield x; }
function* starmap(f, x) { for (const v of it(x)) yield f(...v); }
function reduce(f, x, t) { let first = t === undefined; for (const v of it(x)) { t = first ? v : f(t, v); first = false; } return first ? raise("TypeError") : t; }
function anyOf(x) { for (const v of it(x)) if (truth(v)) return true; return false; }
function allOf(x) { for (const v of it(x)) if (!truth(v)) return false; return true; }

// ---- functions that remember
function memo1(f) { const m = new Map(); return (a) => { const k = typeof a === "object" ? enc(a) : a; let v = m.get(k); if (v === undefined) m.set(k, v = f(a)); return v; }; }
function memo2(f) {
  const m = new Map();
  return (a, b) => {
    const k = (a | 0) === a && (b | 0) === b && a >= 0 && b >= 0 && a < 67108864 && b < 67108864 ? a * 67108864 + b : encs([a, b]);
    let v = m.get(k);
    if (v === undefined) m.set(k, v = f(a, b));
    return v;
  };
}
function memo(f) { const m = new Map(); return (...a) => { const k = encs(a); let v = m.get(k); if (v === undefined) m.set(k, v = f(...a)); return v; }; }

// ---- text
function split(s, sep, n) {
  if (sep === "") raise("ValueError", "empty separator");
  if (n === undefined || n < 0) return sep === null ? strSplit(s, "") : s.split(sep);
  const o = [];
  if (sep === null) {
    s = strip(s, null, -1);
    while (o.length < n && s) { const m = WORDS.exec(s); if (!m) break; o.push(s.slice(0, m.index)); s = s.slice(m.index + m[0].length); }
    if (s) o.push(o.length < n ? s : strip(s, null, 1));
    return o;
  }
  while (o.length < n) { const i = s.indexOf(sep); if (i < 0) break; o.push(s.slice(0, i)); s = s.slice(i + sep.length); }
  o.push(s);
  return o;
}
function rsplit(s, sep, n) {
  if (n === undefined || n < 0) return split(s, sep);
  if (sep === null || sep === "") deopt("rsplit()");
  const o = [];
  while (o.length < n) { const i = s.lastIndexOf(sep); if (i < 0) break; o.unshift(s.slice(i + sep.length)); s = s.slice(0, i); }
  o.unshift(s);
  return o;
}
const LEFT = new RegExp(`^${SPACE}+`), RIGHT = new RegExp(`${SPACE}+$`);
function strip(s, cs, side) {
  if (cs === null) {
    if (side !== 0) return s.replace(side < 0 ? LEFT : RIGHT, "");
    const a = s.charCodeAt(0), b = s.charCodeAt(s.length - 1);
    return a > 32 && a < 127 && b > 32 && b < 127 ? s : strTrim(s);
  }
  let a = 0, b = s.length;
  if (side <= 0) while (a < b && cs.includes(s[a])) a++;
  if (side >= 0) while (b > a && cs.includes(s[b - 1])) b--;
  return s.slice(a, b);
}
function replaces(s, a, b, n) {
  if (a === "") deopt("replace()");
  if (n === undefined || n < 0) return s.replaceAll(a, () => b);
  for (let i = 0, p = 0; i < n; i++) { const j = s.indexOf(a, p); if (j < 0) break; s = s.slice(0, j) + b + s.slice(j + a.length); p = j + b.length; }
  return s;
}
function sfind(s, x, a, b) { const n = s.length; a = a === undefined ? 0 : a < 0 ? Math.max(0, a + n) : a; b = b === undefined ? n : b < 0 ? b + n : Math.min(b, n); if (a > n) return -1; const i = s.indexOf(x, a); return i >= 0 && i + x.length <= b ? i : -1; }
function sindex(s, x, a, b) { const i = sfind(s, x, a, b); return i < 0 ? raise("ValueError", "substring not found") : i; }
function scount(s, x) { if (x === "") return s.length + 1; let n = 0; for (let i = s.indexOf(x); i >= 0; i = s.indexOf(x, i + x.length)) n++; return n; }
const starts = (s, x, a) => (a < 0 && (a = Math.max(0, s.length + a)), a <= s.length) && (Array.isArray(x) ? x.some((y) => s.startsWith(y, a)) : s.startsWith(x, a)), ends = (s, x) => (Array.isArray(x) ? x.some((y) => s.endsWith(y)) : s.endsWith(x));
const ascii = (s) => (/^[\x00-\x7f]*$/.test(s) ? s : deopt("text that is not ASCII"));
function isdigit(s) { for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); if (c > 127) return /^\p{Nd}+$/u.test(s) || !/[^\p{N}]/u.test(s) && deopt("text that is not ASCII"); if (c < 48 || c > 57) return false; } return s.length > 0; }
function isalpha(s) { for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); if (c > 127) return /^\p{L}+$/u.test(s); if (!(c >= 65 && c <= 90 || c >= 97 && c <= 122)) return false; } return s.length > 0; }
function isalnum(s) { for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); if (c > 127) return /^[\p{L}\p{Nd}]+$/u.test(s) || !/[^\p{L}\p{N}]/u.test(s) && deopt("text that is not ASCII"); if (!(c >= 48 && c <= 57 || c >= 65 && c <= 90 || c >= 97 && c <= 122)) return false; } return s.length > 0; }
const isspace = (s) => s.length > 0 && strTrim(s) === "";
const isupper = (s) => s.length === 1 && s < "\x80" ? s >= "A" && s <= "Z" : /[A-Z]/.test(ascii(s)) && !/[a-z]/.test(s), islower = (s) => s.length === 1 && s < "\x80" ? s >= "a" && s <= "z" : /[a-z]/.test(ascii(s)) && !/[A-Z]/.test(s);
const isident = (s) => /^[A-Za-z_][A-Za-z0-9_]*$/.test(ascii(s));
const capitalize = (s) => ascii(s).slice(0, 1).toUpperCase() + s.slice(1).toLowerCase();
const title = (s) => ascii(s).toLowerCase().replace(/[a-z]+/g, (w) => w[0].toUpperCase() + w.slice(1));
const swapcase = (s) => ascii(s).replace(/[a-zA-Z]/g, (c) => (c >= "a" ? c.toUpperCase() : c.toLowerCase()));
const zfill = (s, n) => (s.length >= n ? s : /^[+-]/.test(s) ? s[0] + s.slice(1).padStart(n - 1, "0") : s.padStart(n, "0"));
const ljust = (s, n, c) => (s.length >= n ? s : s + c.repeat(n - s.length)), rjust = (s, n, c) => (s.length >= n ? s : c.repeat(n - s.length) + s);
function center(s, n, c) { const gap = n - s.length; if (gap <= 0) return s; const l = (gap >> 1) + (gap & n & 1); return c.repeat(l) + s + c.repeat(gap - l); }
function partition(s, x) { if (x === "") raise("ValueError", "empty separator"); const i = s.indexOf(x); return i < 0 ? [s, "", ""] : [s.slice(0, i), x, s.slice(i + x.length)]; }
function rpartition(s, x) { if (x === "") raise("ValueError", "empty separator"); const i = s.lastIndexOf(x); return i < 0 ? ["", "", s] : [s.slice(0, i), x, s.slice(i + x.length)]; }
function join(s, xs) { if (!Array.isArray(xs)) xs = [...it(xs)]; for (let i = 0; i < xs.length; i++) if (typeof xs[i] !== "string") raise("TypeError"); return xs.join(s); }
function ordp(s) { return s.length === 1 ? s.charCodeAt(0) : raise("TypeError"); }
function chrp(n) { if (!(n >= 0 && n <= 0xffff) || n >= 0xd800 && n < 0xe000) deopt("chr()"); return String.fromCharCode(n); }
function translate(s, d) { let o = ""; for (let i = 0; i < s.length; i++) { const v = d.get(s.charCodeAt(i)); o += v === undefined ? s[i] : v === null ? "" : typeof v === "number" ? chrp(v) : v; } return o; }
function maketrans(a, b, c) {
  const m = new Map();
  if (a instanceof Map) { for (const [k, v] of a) m.set(typeof k === "string" ? ordp(k) : k, v); return m; }
  if (a.length !== b.length) raise("ValueError");
  for (let i = 0; i < a.length; i++) m.set(a.charCodeAt(i), b.charCodeAt(i));
  if (c) for (const x of c) m.set(x.charCodeAt(0), null);
  return m;
}
function based(n, base, p) { return n < 0 ? "-" + p + neg(n).toString(base) : p + n.toString(base); }

// ---- values as text. d: {n: "i" | "f" | "x" (int or inf) | "m" (int or float)}, L: d, T: [d...] or d, D: [k, v], S: d, Q: d
function str(v, d) { return typeof v === "string" ? v : v instanceof PyObj ? ostr(v) : repr(v, d); }
function ostr(v) { return v.__str___ ? v.__str___() : v instanceof BaseException ? excStr(v) : v.__repr___ ? v.__repr___() : deopt("an object as text"); }
function repr(v, d) {
  if (typeof v === "string") {
    for (let i = 0; i < v.length; i++) { const c = v.charCodeAt(i); if (c > 126 || c < 32 && c !== 10 && c !== 13 && c !== 9) return odd(v); }
    return pyRepr(v);
  }
  if (typeof v === "number") {
    if (d.n === "i") return String(v);
    if (d.n === "f") return floatRepr(v);
    if (d.n === "x" && Number.isInteger(v)) return String(v);
    return !d.n || Number.isInteger(v) ? deopt("int or float") : floatRepr(v);
  }
  if (typeof v === "boolean") return v ? "True" : "False";
  if (v === null) return "None";
  if (typeof v === "bigint") return istr(v);
  if (Array.isArray(v)) {
    if (d.T && !d.L) {
      if (Array.isArray(d.T) && d.T.length !== v.length) deopt("a tuple as text");
      return "(" + v.map((x, i) => repr(x, Array.isArray(d.T) ? d.T[i] : d.T)).join(", ") + (v.length === 1 ? ",)" : ")");
    }
    if (d.T || !d.L) deopt("list or tuple");
    return "[" + v.map((x) => repr(x, d.L)).join(", ") + "]";
  }
  if (v instanceof Map) {
    if (v.od || v.df && !v.df.$n || !d.D) deopt("a dict as text");
    const o = [];
    let all = v;
    if (v.cnt) {
      if (!v.size) return "Counter()";
      all = [...v];
      if (!all.every(([, x]) => isN(x))) deopt("a dict as text");
      all.sort(([, x], [, y]) => (x < y ? 1 : x > y ? -1 : 0));
    }
    for (const [k, x] of all) o.push(repr(k, d.D[0]) + ": " + repr(x, d.D[1]));
    const text = "{" + o.join(", ") + "}";
    return v.cnt ? `Counter(${text})` : v.df ? `defaultdict(<class '${v.df.$n}'>, ${text})` : text;
  }
  if (v instanceof Set) {
    if (v instanceof FSet || !d.S || !(v instanceof OSet) && v.size > 1 && [...v].some((x) => typeof x !== "string")) deopt("a set as text");
    return v.size ? "{" + [...v].map((x) => repr(x, d.S)).join(", ") + "}" : "set()";
  }
  if (v instanceof Deque && d.Q && v.max === Infinity) return "deque([" + [...v].map((x) => repr(x, d.Q)).join(", ") + "])";
  if (v instanceof BaseException) return excRepr(v);
  return v instanceof PyObj && v.__repr___ ? v.__repr___() : deopt("a value as text");
}
function odd(v) {
  let o = "";
  for (const c of pyRepr(v)) {
    const n = c.charCodeAt(0);
    if (n < 32 || n === 127) o += "\\x" + n.toString(16).padStart(2, "0");
    else if (n < 127 || n >= 0xa1 && n <= 0x377 && n !== 0xad || n >= 0x3001 && n <= 0x9fff && n !== 0x3040 && n !== 0x3097 && n !== 0x3098 && !(n > 0x30ff && n < 0x3400) ||
      n >= 0x400 && n < 0x530 || n >= 0x2010 && n < 0x205f && !(n > 0x2027 && n < 0x2030) || n >= 0x2190 && n < 0x2427 || n >= 0x2500 && n < 0x2b74 ||
      n >= 0xac00 && n < 0xd7a4 || n >= 0xff01 && n < 0xffa0) o += c;
    else deopt("a character");
  }
  return o;
}
const FMT = new Map();
function fmt(x, spec, d) {
  if (spec === "") return str(x, d);
  const p = FMT.get(spec) ?? parse(spec);
  if (typeof x === "string") {
    if (p.kind !== "" && p.kind !== "s" || p.sign || p.comma || p.align === "=" || p.alt) deopt("a format");
    return pad(p.places === null ? x : x.slice(0, p.places), p, false);
  }
  if (typeof x !== "number" && typeof x !== "bigint") return x instanceof PyObj && x.__format___ ? x.__format___(spec) : deopt("a format");
  if (p.kind === "f") return typeof x === "number" ? pad(sign(group(fixed(x, p.places), p.comma), p), p, true) : deopt("a format");
  if (p.kind === "") {
    if (p.places !== null || p.alt) deopt("a format");
    return pad(sign(group(repr(x, d), p.comma), p), p, true);
  }
  if ("dxXbo".includes(p.kind)) {
    if (p.places !== null || d.n !== "i" && !(d.n === "x" && Number.isInteger(x))) deopt("a format");
    let s = x.toString({ d: 10, x: 16, X: 16, b: 2, o: 8 }[p.kind]);
    if (p.kind === "X") s = s.toUpperCase();
    if (p.alt) { if (p.align === "=") deopt("a format"); s = s.replace(/^-?/, (m) => m + { x: "0x", X: "0X", b: "0b", o: "0o", d: "" }[p.kind]); }
    if (p.comma && p.kind !== "d") deopt("a format");
    return pad(sign(group(s, p.comma), p), p, true);
  }
  if (typeof x === "bigint" || p.alt) deopt("a format");
  if (p.kind === "%") return pad(sign(group(fixed(x * 100, p.places ?? 6), p.comma) + "%", p), p, true);
  if (p.kind === "e") return pad(sign(scie(x, p.places ?? 6), p), p, true);
  if (p.kind === "g") return pad(sign(group(general(x, p.places ?? 6), p.comma), p), p, true);
  return deopt("a format");
}
function parse(spec) {
  const m = /^(?:(.?)([<>^=]))?([+ -]?)(#?)(0?)(\d*)([,_]?)(?:\.(\d+))?([a-zA-Z%]?)$/.exec(spec);
  if (!m) deopt("a format");
  const p = { fill: m[1] || (m[5] ? "0" : " "), align: m[2] || (m[5] ? "=" : ""), sign: m[3], alt: m[4], width: +m[6] || 0, comma: m[7], places: m[8] === undefined ? null : +m[8], kind: m[9] };
  if (p.kind === "f" || p.kind === "F") { p.kind = "f"; p.places = p.places ?? 6; }
  if (p.align === "=" && p.comma || p.places > 60) deopt("a format");
  if (FMT.size < 1000) FMT.set(spec, p);
  return p;
}
const sign = (s, p) => (p.sign === "+" && s[0] !== "-" ? "+" + s : p.sign === " " && s[0] !== "-" ? " " + s : s);
const group = (s, c) => (c ? s.replace(/^-?\d+/, (w) => w.replace(/\B(?=(\d{3})+$)/g, c)) : s);
function pad(s, p, num) {
  const gap = p.width - s.length;
  if (gap <= 0) return s;
  const a = p.align || (num ? ">" : "<");
  if (a === "<") return s + p.fill.repeat(gap);
  if (a === ">") return p.fill.repeat(gap) + s;
  if (a === "^") return p.fill.repeat(gap >> 1) + s + p.fill.repeat(gap - (gap >> 1));
  return s[0] === "-" || s[0] === "+" || s[0] === " " ? s[0] + p.fill.repeat(gap) + s.slice(1) : p.fill.repeat(gap) + s;
}
function scie(x, n) {
  if (!Number.isFinite(x)) return special(x);
  if (x === 0) return (Object.is(x, -0) ? "-" : "") + "0" + (n ? "." + "0".repeat(n) : "") + "e+00";
  const [d, e] = sci(Math.abs(x), n + 1);
  return (x < 0 ? "-" : "") + d[0] + (n ? "." + d.slice(1) : "") + "e" + exp2(e);
}
function general(x, n) {              // "%.<n>g"
  if (!Number.isFinite(x)) return special(x);
  if (x === 0) return Object.is(x, -0) ? "-0" : "0";
  n = n || 1;
  const s = x < 0 ? "-" : "", [d, e] = sci(Math.abs(x), n), t = d.replace(/0+$/, "");
  if (e < -4 || e >= n) return s + t[0] + (t.length > 1 ? "." + t.slice(1) : "") + "e" + exp2(e);
  if (e < 0) return s + "0." + "0".repeat(-e - 1) + t;
  return s + d.slice(0, e + 1) + (t.length > e + 1 ? "." + t.slice(e + 1) : "");
}
function percent(f, a, d) {           // "%d" % a
  let i = 0;
  const many = Array.isArray(a), xs = many ? a : [a];
  if (many && (!d.T || d.L)) deopt("%");
  const of = (k) => (many ? (Array.isArray(d.T) ? d.T[k] ?? deopt("%") : d.T) : d);
  if (/%(?![%]|[- 0]*\d*(\.\d+)?[srdifegxX])/.test(f.replaceAll("%%", ""))) deopt("%");
  const o = f.replace(/%(%|([- 0]*)(\d*)(?:\.(\d+))?([srdifegxX]))/g, (m, c, fl, w, pl, k) => {
    if (c === "%") return "%";
    if (i >= xs.length) raise("TypeError");
    const x = xs[i], dx = of(i), width = +w || 0, n = pl === undefined ? 6 : +pl;
    i++;
    if (fl.includes(" ")) deopt("%");
    let s;
    if (k === "s" || k === "r") { s = k === "s" ? str(x, dx) : repr(x, dx); if (pl !== undefined) s = s.slice(0, n); }
    else if (typeof x !== "number") { if (typeof x !== "bigint" || !"di".includes(k)) deopt("%"); s = istr(x); }
    else if (k === "d" || k === "i") s = String(toIntp(x));
    else if (k === "f") s = fixed(x, n);
    else if (k === "e") s = scie(x, n);
    else if (k === "g") s = general(x, n);
    else { if (dx.n !== "i") deopt("%"); s = x.toString(16); if (k === "X") s = s.toUpperCase(); }
    if (s.length >= width) return s;
    if (fl.includes("-")) return s.padEnd(width);
    return fl.includes("0") && k !== "s" && k !== "r" ? (s[0] === "-" ? "-" + s.slice(1).padStart(width - 1, "0") : s.padStart(width, "0")) : s.padStart(width);
  });
  if (i < xs.length) raise("TypeError");
  return o;
}
function sformat(f, xs, ds, kw) {     // "{} {:>5}".format(...)
  let auto = 0;
  return f.replace(/\{\{|\}\}|\{([^{}:!]*)(![rs])?(?::([^{}]*))?\}|[{}]/g, (m, name, conv, spec) => {
    if (m === "{{") return "{";
    if (m === "}}") return "}";
    let x, d;
    if (name === "") { x = xs[auto]; d = ds[auto++]; } else if (/^\d+$/.test(name)) { x = xs[+name]; d = ds[+name]; } else if (kw && name in kw) [x, d] = kw[name];
    if (x === undefined) deopt("format()");
    if (conv === "!r") x = repr(x, d); else if (conv === "!s") x = str(x, d);
    return fmt(x, spec ?? "", d);
  });
}

// ---- random: the Mersenne Twister, as Python uses it
class Random extends PyObj {
  constructor(seed) { super(); this.mt = new Uint32Array(624); this.i = 625; this.g = null; this.seed(seed); }
  seed(s) {
    if (s === undefined || s === null) s = Math.floor(Math.random() * 2 ** 48);
    if (typeof s === "boolean") s = Number(s);
    if (typeof s !== "number" || !Number.isInteger(s)) deopt("a seed");
    s = Math.abs(s);
    const key = s >= 4294967296 ? [s % 4294967296, Math.floor(s / 4294967296)] : [s], mt = this.mt;
    const mix = (k) => mt[k - 1] ^ (mt[k - 1] >>> 30);
    this.g = null;
    mt[0] = 19650218;
    for (let k = 1; k < 624; k++) mt[k] = Math.imul(1812433253, mix(k)) + k;
    let i = 1, j = 0;
    for (let k = 624; k; k--) {
      mt[i] = (mt[i] ^ Math.imul(mix(i), 1664525)) + key[j] + j;
      if (++i >= 624) { mt[0] = mt[623]; i = 1; }
      if (++j >= key.length) j = 0;
    }
    for (let k = 623; k; k--) {
      mt[i] = (mt[i] ^ Math.imul(mix(i), 1566083941)) - i;
      if (++i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000;
    this.i = 624;
    return null;
  }
  u32() {
    const mt = this.mt;
    if (this.i >= 624) {
      for (let k = 0; k < 624; k++) { const y = (mt[k] & 0x80000000) | (mt[k === 623 ? 0 : k + 1] & 0x7fffffff); mt[k] = mt[k < 227 ? k + 397 : k - 227] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0); }
      this.i = 0;
    }
    let y = mt[this.i++];
    y ^= y >>> 11; y ^= (y << 7) & 0x9d2c5680; y ^= (y << 15) & 0xefc60000; y ^= y >>> 18;
    return y >>> 0;
  }
  random() { const a = this.u32() >>> 5, b = this.u32() >>> 6; return (a * 67108864 + b) * (1 / 9007199254740992); }
  bits(k) {
    if (k <= 32) return k === 0 ? 0 : this.u32() >>> (32 - k);
    if (k > 53) deopt("many bits");
    const lo = this.u32();
    return (this.u32() >>> (64 - k)) * 4294967296 + lo;
  }
  below(n) {
    if (typeof n !== "number") deopt("a large range");
    let k = 0;
    for (let m = n; m >= 1; m = Math.floor(m / 2)) k++;
    let r = this.bits(k);
    while (r >= n) r = this.bits(k);
    return r;
  }
  randrange(a, b, s) {
    if (b === undefined) { if (a <= 0) raise("ValueError"); return this.below(a); }
    const w = b - a;
    if (s === undefined || s === 1) { if (w <= 0) raise("ValueError"); return a + this.below(w); }
    const n = s > 0 ? Math.floor((w + s - 1) / s) : Math.floor((w + s + 1) / s);
    if (!(n > 0)) raise("ValueError");
    return a + s * this.below(n);
  }
  randint(a, b) { return this.randrange(a, b + 1); }
  choice(xs) { if (typeof xs !== "string" && !Array.isArray(xs)) deopt("choice()"); if (!xs.length) raise("IndexError"); return xs[this.below(xs.length)]; }
  shuffle(xs) { if (!Array.isArray(xs)) deopt("shuffle()"); for (let i = xs.length - 1; i > 0; i--) { const j = this.below(i + 1), t = xs[i]; xs[i] = xs[j]; xs[j] = t; } return null; }
  uniform(a, b) { return a + (b - a) * this.random(); }
  sampleRange(n, k) {                  // of a long range, without making a list of it
    if (!(n > 100 && k <= 5)) return this.sample(Array.from({ length: n }, (_, i) => i), k);
    const o = [];
    while (o.length < k) { const j = this.below(n); if (!o.includes(j)) o.push(j); }
    return o;
  }
  sample(p, k) {
    if (typeof p !== "string" && !Array.isArray(p)) deopt("sample()");
    const n = p.length, o = [];
    if (!(k >= 0 && k <= n)) raise("ValueError");
    let size = 21;
    if (k > 5) size += 4 ** Math.ceil(Math.log(k * 3) / Math.log(4));
    if (n <= size) { const pool = [...p]; for (let i = 0; i < k; i++) { const j = this.below(n - i); o.push(pool[j]); pool[j] = pool[n - i - 1]; } }
    else { const seen = new Set(); for (let i = 0; i < k; i++) { let j = this.below(n); while (seen.has(j)) j = this.below(n); seen.add(j); o.push(p[j]); } }
    return o;
  }
  choices(p, k) { const n = p.length; if (!n) raise("IndexError"); const o = []; for (let i = 0; i < k; i++) o.push(p[Math.floor(this.random() * n)]); return o; }
  gauss(mu, sigma) {
    let z = this.g;
    this.g = null;
    if (z === null) { const x = this.random() * 2 * Math.PI, q = Math.sqrt(-2 * Math.log(1 - this.random())); z = Math.cos(x) * q; this.g = Math.sin(x) * q; }
    return mu + z * sigma;
  }
}
let RND = null;
const rnd = () => RND ?? (RND = new Random());

// ---- objects
function copyOf(x) {
  if (Array.isArray(x)) return x.slice();
  if (x instanceof Map) return dcopy(x);
  if (x instanceof Set) return new (like(x))(x);
  if (x instanceof Deque) return new Deque(x, x.max);
  if (x instanceof PyObj) return x.__copy___ || x instanceof Random ? deopt("copy()") : x.constructor.$enum ? x : Object.assign(Object.create(Object.getPrototypeOf(x)), x);
  return typeof x === "object" && x !== null ? deopt("copy()") : x;
}
function deepcopy(x, seen) {
  if (typeof x !== "object" || x === null) return x;
  seen = seen ?? new Map();
  if (seen.has(x)) return seen.get(x);
  let o;
  if (Array.isArray(x)) { seen.set(x, o = []); for (const y of x) o.push(deepcopy(y, seen)); return o; }
  if (x instanceof Map) { o = new (like(x))(); if (x.df) o.df = x.df; if (x.cnt) o.cnt = true; if (x.od) o.od = true; seen.set(x, o); for (const [k, v] of x) o.set(k, deepcopy(v, seen)); return o; }
  if (x instanceof Set) return new (like(x))(x);
  if (x instanceof Deque) { o = new Deque(null, x.max); seen.set(x, o); for (const y of x) o.push(deepcopy(y, seen)); return o; }
  if (!(x instanceof PyObj) || x.__deepcopy___ || x instanceof Random) deopt("deepcopy()");
  if (x.constructor.$enum) return x;
  o = Object.create(Object.getPrototypeOf(x));
  seen.set(x, o);
  for (const k of Object.keys(x)) o[k] = deepcopy(x[k], seen);
  return o;
}

function enumItem(C, name, value) {
  const o = new C();
  o.name_ = name;
  o.value_ = value;
  C[name + "_"] = o;
  C.$enum = true;
  (C.$all = C.$all ?? []).push(o);
}
function enumOf(C, v) { for (const o of C.$all) if (deq(o.value_, v)) return o; return raise("ValueError"); }
function enumAt(C, n) { for (const o of C.$all) if (o.name_ === n) return o; return missing(n); }

// ---- regular expressions
class Rx {
  constructor(src, flags, n, names, order, ascii, safe) {
    Object.assign(this, { src, flags, n, names, order, ascii, safe, last: "", one: null, rest: null, full: null });
  }
  check(s) {
    if (s !== this.last) {
      if (this.ascii && /[^\x00-\x7f]/.test(s)) deopt("a regular expression on text that is not ASCII");
      this.last = s;
    }
  }
  exec(how, s, pos) {
    if (this.ascii) this.check(s);
    const r = this[how] ??= new RegExp(how === "full" ? `(?:${this.src})(?![^])` : this.src, this.flags + (how === "rest" ? "g" : "y"));
    r.lastIndex = pos < 0 ? 0 : pos;
    const m = r.exec(s);
    return m;
  }
  match(s, pos = 0) { const m = this.exec("one", s, pos); return m && new Mt(this, m, pos); }
  fullmatch(s, pos = 0) { const m = this.exec("full", s, pos); return m && new Mt(this, m, pos); }
  search(s, pos = 0) { const m = this.exec("rest", s, pos); return m && new Mt(this, m, pos); }
  *each(s) {
    for (let pos = 0; pos <= s.length;) {
      const m = this.exec("rest", s, pos);
      if (m === null) return;
      yield m;
      pos = m.index + m[0].length;
      if (m[0] === "") {
        if (!this.safe) deopt("an empty match");
        pos++;
      }
    }
  }
  all(s) { const o = []; for (const m of this.each(s)) o.push(new Mt(this, m, 0)); return o; }
  findall(s) {
    const o = [];
    for (const m of this.each(s)) o.push(this.n === 0 ? m[0] : this.n === 1 ? m[1] ?? "" : Array.from(m).slice(1).map((x) => x ?? ""));
    return o;
  }
  split(s, n) {
    const o = [];
    let at = 0, k = 0;
    for (const m of this.each(s)) {
      if (n > 0 && k++ >= n) break;
      o.push(s.slice(at, m.index));
      for (let i = 1; i <= this.n; i++) o.push(m[i] ?? null);
      at = m.index + m[0].length;
    }
    o.push(s.slice(at));
    return o;
  }
  sub(f, s, n, raw) {
    let o = "", at = 0, k = 0;
    for (const m of this.each(s)) {
      if (n > 0 && k++ >= n) break;
      o += s.slice(at, m.index) + f(raw ? m : new Mt(this, m, 0));
      at = m.index + m[0].length;
    }
    return at === 0 && o === "" ? s : o + s.slice(at);
  }
}
class Mt {
  constructor(rx, m, pos) { this.rx = rx; this.m = m; this.pos = pos; }
  get string() { return this.m.input; }
  get lastindex() { for (let k = this.rx.order.length - 1; k >= 0; k--) if (this.m[this.rx.order[k]] !== undefined) return this.rx.order[k]; return null; }
  get lastgroup() { const i = this.lastindex; return i === null ? null : this.rx.names[i - 1]; }
  number(k) {
    const i = typeof k === "string" ? this.rx.names.indexOf(k) + 1 : Number(k);
    if (!(i >= 0 && i <= this.rx.n) || typeof k === "string" && i === 0) raise("IndexError", "no such group");
    return i;
  }
  group(k) { return this.m[this.number(k)] ?? null; }
  groups(other = null) { return Array.from(this.m).slice(1).map((x) => x ?? other); }
  groupdict() { const d = new Map(); this.rx.names.forEach((k, i) => { if (k !== null) d.set(k, this.m[i + 1] ?? null); }); return d; }
  place(k) {
    const i = this.number(k);
    if (i === 0) return [this.m.index, this.m.index + this.m[0].length];
    const r = new RegExp(`(?:${this.rx.src})`, this.rx.flags + "dy");
    r.lastIndex = this.m.index;
    const m = r.exec(this.m.input);
    if (m === null || m[0].length !== this.m[0].length) deopt("a match");
    return m.indices[i] ?? [-1, -1];
  }
  start(k = 0) { return k === 0 ? this.m.index : this.place(k)[0]; }
  end(k = 0) { return k === 0 ? this.m.index + this.m[0].length : this.place(k)[1]; }
}
function plainly(text) {
  if (text.includes("\\")) deopt("a backslash in what re.sub puts in");
  return () => text;
}

// ---- the outside world
let obuf = [], opend = "", osize = 0, odone = 0;
const oerr = [], T0 = performance.now();
function pout(s) {
  obuf.push(s);
  if ((osize += s.length) > 65536) {
    opend += obuf.join("");
    obuf = [];
    osize = 0;
    if (CANSEND && performance.now() - T0 > 2000) { flushText(opend); opend = ""; }
  }
}
function flushText(text) {
  text = veil(text);
  if (EOL !== "\n") text = text.replaceAll("\n", EOL);
  let data = Buffer.from(text, "utf8");
  odone += data.length;
  if (tty) { process.stdout.write(text); return; }
  while (data.length) {
    try { data = data.subarray(fs.writeSync(1, data)); }
    catch (e) { if (e.code === "EAGAIN") continue; process.exit(e.code === "EPIPE" ? 0 : 1); }
  }
}
function perr(s) { oerr.push(s); }
function pyOpen(path) {
  const r = readFile(path);
  if (r instanceof Err) { if (String(r.error).startsWith("FileNotFoundError")) raise("FileNotFoundError"); deopt("a file"); }
  if (/[\ud800-\udfff]/.test(r.value)) deopt("a character past U+FFFF");
  return new PyFile(r.value);
}
class PyFile {
  constructor(s) { this.s = s; this.at = 0; }
  read() { const r = this.s.slice(this.at); this.at = this.s.length; return r; }
  readline() { if (this.at >= this.s.length) return ""; let i = this.s.indexOf("\n", this.at); i = i < 0 ? this.s.length : i + 1; const r = this.s.slice(this.at, i); this.at = i; return r; }
  readlines() { return [...this]; }
  next() { const v = this.readline(); return { done: v === "", value: v }; }
  [Symbol.iterator]() { return this; }
}
function pyRun(main) {
  Error.stackTraceLimit = 20;
  let code = 0;
  try { main(); }
  catch (e) {
    const c = e instanceof E.SystemExit ? e.args_[0] : undefined;
    if (e instanceof E.SystemExit && (c === undefined || c === null)) code = 0;
    else if (e instanceof E.SystemExit && typeof c === "number") code = c & 255;
    else if (e instanceof E.SystemExit && typeof c === "string") { perr(c + "\n"); code = 1; }
    else code = -1;
    if (code === -1 || code === SMALL || code === ONE || code === QUICK || code === 134) {
      if (WHY) process.stderr.write("deopt: " + (e.stack || e.constructor.name + " " + JSON.stringify(e.args_)) + "\n");
      process.exit(CANSEND ? DEOPT + Math.min(odone, DEOPT - 1) : SMALL);
    }
  }
  flushText(opend + obuf.join(""));
  if (oerr.length) process.stderr.write(oerr.join("").replaceAll("\n", EOL));
  process.exitCode = code === 1 ? ONE : code === 0 && performance.now() - T0 < 25 ? QUICK : code;        // 1 is what Node.js itself uses when it cannot run the program
}
