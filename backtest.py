"""Re-run a bundled strategy against the example or two local CSV.GZ files.

This portable viewer runs *trusted* code in child interpreters. A child is not
an OS sandbox. Never use a strategy downloaded from an untrusted source here.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys

import numpy as np
import pandas as pd
from arena import stream
from arena_v2 import CashBook, Tape, validate_orders, export

ROOT = Path(__file__).resolve().parent
INDEX = json.loads((ROOT / "strategies/manifest.json").read_bytes())


def demo():
    db = ROOT / "data/demo.sqlite3"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as con:
        rows = pd.read_sql_query("SELECT * FROM bars ORDER BY trade_date,sid", con)
    for day, group in rows.groupby("trade_date", sort=True):
        yield int(day), group.set_index("sid")


def send(p, obj):
    p.stdin.write(json.dumps(obj).encode() + b"\n")
    p.stdin.flush()


def read(p):
    s = p.stdout.readline(16384)
    if not s.endswith(b"\n"):
        raise RuntimeError("Incomplete worker response")
    output = json.loads(s)
    if "error" in output:
        raise RuntimeError(output)
    return output


def launch(seat):
    env = {k: os.environ[k] for k in ["SYSTEMROOT", "TEMP", "TMP", "WINDIR"] if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.Popen([sys.executable, "-I", "-B", ROOT / "worker.py"], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)


def initialize(p, seat):
    row = INDEX[seat]
    raw = (ROOT / row["file"]).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != row["sha256"]:
        raise ValueError("Source hash mismatch for " + seat)
    if not read(p).get("ready"):
        raise RuntimeError("Worker startup")
    send(p, dict(bytes=len(raw), sha256=digest))
    p.stdin.write(raw)
    p.stdin.flush()
    if read(p) != {"source": digest}:
        raise RuntimeError("Worker loaded a different submission")


def decide(p, book, step, window):
    n = window.shape[-1]
    a = book.account(n)
    send(p, dict(step=step, n=n, cash=a["cash"], equity=a["equity"], full=window.ndim == 3))
    p.stdin.write(memoryview(window).cast("B"))
    for key in ("shares", "sellable", "mark"):
        p.stdin.write(memoryview(a[key]).cast("B"))
    p.stdin.flush()
    result = read(p)
    pairs = result["orders"]
    if result["step"] != step or len(pairs) != len(dict(pairs)):
        raise ValueError("Invalid response")
    return validate_orders(dict(pairs), n, a)


def play(seats, data, out):
    if out.exists():
        raise FileExistsError("Choose a new directory with --out")
    books = {s: CashBook() for s in seats}
    tape = Tape()
    if data:
        training, live = (stream([Path(f)]) for f in data)
        for d, frame in training:
            if d >= 20250601:
                raise ValueError("Late training record")
            tape.push(d, frame)
    else:
        live = demo()
        for _ in range(121):
            tape.push(*next(live))
    if len(tape.days) < 121:
        raise ValueError("Insufficient warm-up history")
    workers = {}
    try:
        for k in books:
            workers[k] = launch(k)
            initialize(workers[k], k)
        for step, (day, frame) in enumerate(live):
            if data and day < 20250601:
                raise ValueError("Invalid evaluation date")
            # All orders are collected before appending today's market.
            window = np.stack(list(tape.view().values())) if not step else tape.days[-1]
            choices = {k: decide(workers[k], b, step, window) for k, b in books.items()}
            today = tape.push(day, frame)
            for k, book in books.items():
                book.settle(day, today, choices[k])
        if not next(iter(books.values())).log:
            raise ValueError("Empty evaluation")
        export(books, out)
        for k in sorted(books, key=lambda s: books[s].score()):
            b = books[k]
            print(f"{k}  equity={b.equity:,.2f}  drawdown={b.mdd:.2%}  fees={b.cost:,.2f}")
    finally:
        for child in workers.values():
            try:
                child.stdin.close()
                child.wait(4)
            except (OSError, subprocess.TimeoutExpired):
                child.kill()
                child.wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seats", default="GH", help="A-F for episode 1, GH for episode 2")
    ap.add_argument("--data", nargs=2, metavar=("TRAIN_GZ", "TEST_GZ"))
    ap.add_argument("--out", type=Path, default=Path("demo-output"))
    args = ap.parse_args()
    if not args.seats or not all(k in INDEX for k in args.seats) or len(set(args.seats)) != len(args.seats):
        ap.error("Choose a nonempty subset of ABCDEFGH without duplicates")
    if not args.data:
        print("SYNTHETIC EXAMPLE / 80 sessions / not the video results")
    play(args.seats, args.data, args.out)
