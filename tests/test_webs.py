"""Web applications that a visitor can take over, and those that he cannot."""
import ast

import pytest

from aleron import pysafe, webs

FLASK = """from flask import Flask, request, redirect, render_template_string, send_file, make_response, jsonify
app = Flask(__name__)
@app.route("/a/<name>")
def a(name):
    q = request.args.get("q", "")
    f = request.files["f"]
    """
FAST = """from fastapi import FastAPI, Depends
from fastapi.responses import HTMLResponse, RedirectResponse, FileResponse
app = FastAPI()
@app.get("/a/{name}", response_class=HTMLResponse)
def a(name: str, q: str = "", n: int = 0, db: str = Depends(get)):
    """
SERVER = """from http.server import BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
class H(BaseHTTPRequestHandler):
    def do_GET(self):
        q = parse_qs(urlparse(self.path).query)
        name = q.get("name", [""])[0]
        """


def found(src):
    return [d.code for d in webs.find(ast.parse(src), src)]


@pytest.mark.parametrize("src", [
    FLASK + "return f'Hello {name}'", FLASK + "return '<p>' + q + '</p>'", FLASK + "return '<p>%s</p>' % q, 200", FLASK + "page = f'<p>{q}</p>'\n    return page",
    FLASK + "return '<p>{}</p>'.format(request.form['x'].strip())", FLASK + "return render_template_string('<p>' + q)", FLASK + "return make_response(f'<p>{q}</p>')",
    FLASK + "return send_file('up/' + q)", FLASK + "return open(f'up/{name}').read()", FLASK + "f.save('up/' + f.filename)",
    FLASK + "import os\n    p = os.path.join('up', q)\n    with open(p) as g: return g.read()", FLASK + "return redirect(q)", FLASK + "return redirect(request.args['next'] or '/')",
    FAST + "return f'<p>{q}</p>'", FAST + "return HTMLResponse('<p>' + name + '</p>')", FAST + "return FileResponse('up/' + name)", FAST + "return RedirectResponse(q)",
    SERVER + "self.wfile.write(f'<p>{name}</p>'.encode())", SERVER + "open(self.path[1:])", "import zipfile\nfor n in z.namelist():\n    open('out/' + n, 'wb')",
    "from flask import Flask\nfrom jinja2 import Template\ndef f():\n    return Template(request.args['t']).render()"])
def test_what_a_visitor_sends(src):
    assert found(src) == ["E0710"], src


@pytest.mark.parametrize("src", [
    FLASK + "return f'<p>{escape(q)}</p>'", FLASK + "return jsonify(q=q)", FLASK + "return {'q': f'<p>{q}</p>'}", FLASK + "return f'<p>{int(q)}</p>'",
    FLASK + "if q not in ('a', 'b'): return 'no'\n    return open('up/' + q).read()", FLASK + "f.save('up/' + secure_filename(f.filename))",
    FLASK + "return render_template_string('<p>{{ q }}</p>', q=q)", FLASK + "return redirect(url_for('a', name=q))", FLASK + "return redirect(f'/a/{q}')",
    FLASK + "return f'{q}', 200, {'Content-Type': 'text/plain'}", FLASK + "return 'Hello'", FLASK + "return f'<p>{len(q)}</p>'",
    FAST.replace(", response_class=HTMLResponse", "") + "return f'<p>{q}</p>'", FAST + "return f'<p>{n}</p>'", FAST + "return f'<p>{db}</p>'",
    SERVER + "self.wfile.write(json.dumps({'a': name}).encode())", SERVER + "if name.isalnum(): open(name)",
    "def a(request):\n    return f'<p>{request.args}</p>'", "import zipfile\nfor n in z.namelist():\n    if '..' not in n: open('out/' + n, 'wb')",
    "with open('a.txt') as f:\n    print(f.read())"])
def test_what_he_does_not_reach(src):
    assert found(src) == [], src


@pytest.mark.parametrize("src,code", [
    ("import flask\napp.run(debug=True, host='0.0.0.0')", "E0711"), ("import flask\napp.run(debug=True)", "W0702"), ("import flask\napp.run()", None),
    ("app.run(debug=True)", None), ("import flask\napp.secret_key = 'dev'", "E0708"), ("import flask\napp.config['SECRET_KEY'] = 'x'", "E0708"),
    ("import flask, secrets\napp.secret_key = secrets.token_hex()", None), ("import jwt\njwt.encode({}, 'k')", "E0708"), ("import jwt\njwt.encode({}, key)", None),
    ("import jwt\njwt.decode(t, options={'verify_signature': False})", "E0711"), ("import jwt\njwt.decode(t, k, algorithms=['HS256'])", None),
    ("import fastapi\napp.add_middleware(C, allow_origins=['*'], allow_credentials=True)", "E0711"), ("import fastapi\napp.add_middleware(C, allow_origins=['*'])", None),
    ("import hmac\nhmac.new(k, m, 'sha256').hexdigest() == s", "W0702"), ("import hmac\na = hmac.new(k, m, 'sha256').hexdigest()\nif s != a: pass", "W0702"),
    ("import hmac, hashlib\nhashlib.sha256(m).hexdigest() == s", None), ("import tempfile\ntempfile.mktemp()", "W0702"), ("import tempfile\ntempfile.mkstemp()", None),
    ("import os\nos.chmod('a', 0o777)", "W0702"), ("import os\nos.chmod('a', 0o644)", None), ("AES.new(k, AES.MODE_ECB)", "W0702"),
    ("import hashlib\nhashlib.pbkdf2_hmac('sha256', passw, b'salt', 1000)", "W0702"), ("import hashlib\nhashlib.pbkdf2_hmac('sha256', passw, salt, 600000)", None),
    ("import logging\nlogging.info('in: %s', password)", "W0702"), ("import logging\nlogging.info('password reset for %s', user)", None),
    ("import sqlite3\nif row['password'] == password: pass", "W0702"), ("import sqlite3\nif row['password_hash'] == h(password): pass", None),
    ("if password == confirm_password: pass", None)])
def test_protections(src, code):
    if any(w in src for w in webs.WORDS):
        assert found(src) == ([code] if code else []), src


def test_it_is_part_of_the_check():
    assert "E0710" in {d.code for d in pysafe.safety_checks(FLASK + "return f'Hello {name}'")}
    assert "E0707" in {d.code for d in pysafe.safety_checks("from sqlalchemy import text\ndef f(s, n): return s.execute(text(f\"select * from t where a = '{n}'\"))")}
    assert "E0701" in {d.code for d in pysafe.safety_checks("import pandas as pd\npd.read_pickle('a.pkl')")}
