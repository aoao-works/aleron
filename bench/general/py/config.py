import sys


def parse(text):
    settings, errors = {}, []
    for n, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            errors.append(f"line {n}: no '='")
            continue
        key, value = (p.strip() for p in line.split("=", 1))
        if key == "port":
            if not value.isdigit() or not 1 <= int(value) <= 65535:
                errors.append(f"line {n}: bad port {value}")
                continue
        if key == "workers" and not value.isdigit():
            errors.append(f"line {n}: bad workers {value}")
            continue
        settings[key] = value
    return settings, errors


try:
    with open("app.conf", encoding="utf-8") as f:
        settings, errors = parse(f.read())
except OSError as e:
    print(f"error: {e}")
    sys.exit(1)
for k, v in sorted(settings.items()):
    print(f"{k}={v}")
for e in errors:
    print(e)
