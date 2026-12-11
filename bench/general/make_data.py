"""Data files of the general-purpose programs (deterministic)."""
import random
from pathlib import Path

D = Path(__file__).resolve().parent / "data"
D.mkdir(exist_ok=True)
r = random.Random(7)
VOCAB = ["".join(r.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(r.randint(2, 7))) for _ in range(900)]
words = [VOCAB[min(int(r.expovariate(1 / 120)), 899)] for _ in range(60000)]
(D / "words.txt").write_text("\n".join(" ".join(words[i:i + 12]) for i in range(0, len(words), 12)) + "\n", encoding="utf-8")
lines = ["region,product,units,price"]
for i in range(4000):
    units = "n/a" if i % 571 == 13 else str(r.randint(1, 40))
    lines.append(f"{r.choice(['north', 'south', 'east', 'west'])},p{r.randint(1, 30)},{units},{r.randint(100, 9999) / 100}")
(D / "sales.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
(D / "app.conf").write_text("# settings\nname = demo\nport = 8080\nworkers=4\nratio = 0.25\nport = 99999\nbroken line\n\nworkers = many\n", encoding="utf-8")
