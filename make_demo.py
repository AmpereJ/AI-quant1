"""Build reproducible synthetic bars from scratch. No downloads or market quotes."""
import datetime as dt
from pathlib import Path
import random
import sqlite3

DB = Path(__file__).resolve().parent / "data" / "demo.sqlite3"


def main():
    prng = random.Random(702)
    # The timeline uses synthetic weekdays, not an exchange calendar.
    day = dt.date(2001, 1, 1)
    prev = [prng.uniform(4, 55) for _ in range(128)]
    if DB.exists():
        raise FileExistsError("The example already exists. Move it aside to regenerate.")
    with sqlite3.connect(DB) as conn:
        conn.execute("""CREATE TABLE bars(
            trade_date INTEGER, sid TEXT, open REAL, high REAL, low REAL,
            close REAL, pre_close REAL, vol REAL, amount REAL,
            PRIMARY KEY(trade_date, sid)) WITHOUT ROWID""")
        for i in range(201):
            drift = [0.001, -0.0008, 0.002, 0.004, -0.003, 0.002][min(5, i // 34)]
            rows = []
            for j, p in enumerate(prev):
                opening = round(p * (1 + prng.gauss(0, 0.006)), 2)
                change = max(-0.085, min(0.085, drift + prng.gauss(0, 0.025)))
                close = round(opening * (1 + change), 2)
                volume = prng.randrange(24000, 180000)
                high = round(max(opening, close) * 1.01, 2)
                low = round(min(opening, close) * 0.99, 2)
                amount = round(volume * (opening + close) / 20, 2)
                rows.append((int(day.strftime("%Y%m%d")), f"SIM{j:03d}", opening,
                             high, low, close, round(p, 2), volume, amount))
                prev[j] = close
            conn.executemany("INSERT INTO bars VALUES (?,?,?,?,?,?,?,?,?)", rows)
            day += dt.timedelta(days=3 if day.weekday() == 4 else 1)
    print("201 synthetic sessions × 128 symbols")


if __name__ == "__main__":
    main()
