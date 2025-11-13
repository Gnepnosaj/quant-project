from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Iterable, List

import yfinance as yf

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT = DATA_DIR / "sector_map.csv"


def read_tickers(path: Path | None) -> List[str]:
    if path is None:
        raise ValueError("Please provide --tickers-file for sector map generation.")
    if not path.exists():
        raise FileNotFoundError(f"Ticker file not found: {path}")
    return [line.strip().upper() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_existing_map(path: Path) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not path.exists():
        return mapping
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ticker = row.get("ticker")
            sector = row.get("sector")
            if ticker:
                mapping[ticker.upper()] = sector or "Other"
    return mapping


def fetch_sector(ticker: str) -> str:
    try:
        info = yf.Ticker(ticker).info
    except Exception:
        info = {}
    sector = info.get("sector") or info.get("industry") or "Other"
    return sector or "Other"


def build_sector_map(tickers: Iterable[str], existing: Dict[str, str]) -> Dict[str, str]:
    updated = dict(existing)
    missing = []
    for ticker in tickers:
        if ticker in updated:
            continue
        sector = fetch_sector(ticker)
        updated[ticker] = sector
        if sector == "Other":
            missing.append(ticker)
    if missing:
        print(f"Tickers without explicit sector (defaulted to 'Other'): {', '.join(missing)}")
    return updated


def save_mapping(mapping: Dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(mapping.items())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ticker", "sector"])
        writer.writerows(rows)
    print(f"Saved sector map for {len(rows)} tickers to {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or update the sector map CSV using yfinance metadata.")
    parser.add_argument("--tickers-file", type=str, required=True, help="Path to a newline-separated ticker list.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Destination CSV for ticker-sector map.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tickers = read_tickers(Path(args.tickers_file))
    existing = load_existing_map(Path(args.output))
    mapping = build_sector_map(tickers, existing)
    save_mapping(mapping, Path(args.output))


if __name__ == "__main__":
    main()
