"""Turn Kerala's daily disease reports (PDF) into monthly district counts.

    python experiments/read_daily_reports.py --pdfs folder/of/reports --out kerala_2026.csv

Every day the Kerala Directorate of Health Services publishes one PDF with the
day's new confirmed patients per district, and the state's running total for the
month. This adds up the days. A few days are never published, so each month is
then scaled to the state's own total for that month. A month is written only if
at least 25 of its days were read and its last day's running total is there.

Some reports are scanned pictures that no program here can read. Type those into
a CSV (date, code, and one column per illness) and pass it with ``--typed``.

Needs the ``pdftotext`` command (poppler).
"""

from __future__ import annotations

import argparse
import calendar
import csv
import re
import subprocess
from collections import defaultdict
from pathlib import Path

CODES = {
    "TVM": "Thiruvananthapuram", "KLM": "Kollam", "PTA": "Pathanamthitta", "IDK": "Idukki",
    "KTM": "Kottayam", "ALP": "Alappuzha", "EKM": "Ernakulam", "TSR": "Thrissur",
    "PKD": "Palakkad", "MPM": "Malappuram", "KKD": "Kozhikode", "WYD": "Wayanad",
    "KNR": "Kannur", "KSD": "Kasaragod",
}
# Position after the district code: fever 2, chikungunya 3, dengue 3, leptospirosis 3.
COLUMNS = {"dengue_confirmed_cases": 6, "leptospirosis_confirmed_cases": 9}
STATE_ROWS = {
    "dengue_confirmed_cases": r"Dengue(?: Fever)?", "leptospirosis_confirmed_cases": r"Leptospirosis",
}
MIN_DAYS = 25


def number(cell: str) -> int:
    return 0 if cell in "-–—" else int(cell)


def read_report(text: str) -> tuple[str, dict, dict]:
    """``(YYYY-MM-DD, {(district, indicator): new today}, {indicator: month so far})``."""
    found = re.search(
        r"ANALYSIS OF COMMUNICABLE.*?(\d{1,2})\s?[-./]\s?(\d{1,2})\s?[-./]\s?(\d{2,4})", text, re.S
    ) or re.search(r"DISTRICT WISE DAILY.*?(\d{1,2})[-./](\d{1,2})[-./](\d{2,4})", text, re.S)
    if not found:
        raise ValueError("no district table date")
    day, month, year = (int(x) for x in found.groups())
    stamp = f"{2000 + year % 100}-{month:02d}-{day:02d}"

    today: dict[tuple[str, str], int] = {}
    total = None
    for line in text.splitlines():
        row = re.match(r"\s*(?:\d{1,2}\s+)?([A-Z]{3,5})\s+(\d.*)$", line)
        if not row:
            continue
        cells = row.group(2).split()
        # Later pages list the places patients came from, also by district code.
        if len(cells) < 15 or not all(c in "-–—" or c.isdigit() for c in cells[:11]):
            continue
        if row.group(1) in ("TOT", "TOTAL"):
            total = cells
        elif row.group(1) in CODES:
            for name, at in COLUMNS.items():
                today[(CODES[row.group(1)], name)] = number(cells[at])
    if len(today) != len(CODES) * len(COLUMNS) or total is None:
        raise ValueError("district table incomplete")
    for name, at in COLUMNS.items():
        if sum(v for (_, n), v in today.items() if n == name) != number(total[at]):
            raise ValueError(f"{name}: districts do not add up to the printed total")

    so_far = {}
    for name, label in STATE_ROWS.items():
        row = re.search(rf"^\s*\d+\s+{label}\s+(.*)$", text, re.M)
        cells = row.group(1).split() if row else []
        if len(cells) == 12:  # 4 for the day, 4 for the month, 4 for the year
            so_far[name] = number(cells[6])
    return stamp, today, so_far


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdfs", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--typed", help="scanned days typed by hand")
    parser.add_argument("--daily-out", help="also save the count for every day read")
    args = parser.parse_args()

    days: dict[str, tuple[dict, dict]] = {}
    for pdf in sorted(Path(args.pdfs).glob("*.pdf")):
        text = subprocess.run(
            ["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True, check=True
        ).stdout
        try:
            stamp, today, so_far = read_report(text)
        except ValueError as why:
            print(f"skipped {pdf.name}: {why}")
            continue
        days[stamp] = (today, so_far)

    if args.typed:
        typed = defaultdict(dict)
        with open(args.typed, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                for name in COLUMNS:
                    typed[row["date"]][(CODES[row["code"]], name)] = int(row[name])
        for stamp, today in typed.items():
            if len(today) != len(CODES) * len(COLUMNS):
                raise SystemExit(f"{stamp}: typed day is incomplete")
            days.setdefault(stamp, (today, {}))
    if args.daily_out:
        with open(args.daily_out, "w", newline="", encoding="utf-8") as fh:
            out = csv.writer(fh)
            out.writerow(["date", "district", "indicator", "value"])
            out.writerows((s, d, n, v) for s in sorted(days) for (d, n), v in days[s][0].items())

    by_month = defaultdict(list)
    for stamp in days:
        by_month[stamp[:7]].append(stamp)
    rows = []
    for month, stamps in sorted(by_month.items()):
        length = calendar.monthrange(int(month[:4]), int(month[5:]))[1]
        final = days.get(f"{month}-{length:02d}")
        if len(stamps) < MIN_DAYS or final is None or len(final[1]) != len(COLUMNS):
            print(f"{month}: only {len(stamps)} of {length} days usable, month left out")
            continue
        for name in COLUMNS:
            summed = {d: sum(days[s][0][(d, name)] for s in stamps) for d in CODES.values()}
            read, official = sum(summed.values()), final[1][name]
            print(f"{month} {name}: read {read}, state total {official}, {len(stamps)}/{length} days")
            if not 0.8 <= read / official <= 1.02:
                raise SystemExit("the days do not match the state's own total; check the reports")
            rows += [(month, d, name, round(v * official / read, 1)) for d, v in summed.items()]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        out = csv.writer(fh)
        out.writerow(["month", "district", "indicator", "value"])
        out.writerows(rows)


if __name__ == "__main__":
    main()
