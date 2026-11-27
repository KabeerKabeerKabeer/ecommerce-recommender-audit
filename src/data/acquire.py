"""RetailRocket dataset acquisition and CSV schema validation."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

DATASET_SLUG = "retailrocket/ecommerce-dataset"

EXPECTED_FILES: dict[str, list[str]] = {
    "events.csv": ["timestamp", "visitorid", "event", "itemid", "transactionid"],
    "item_properties_part1.csv": ["timestamp", "itemid", "property", "value"],
    "item_properties_part2.csv": ["timestamp", "itemid", "property", "value"],
    "category_tree.csv": ["categoryid", "parentid"],
}

EXPECTED_ROW_COUNTS: dict[str, int] = {
    "events.csv": 2_756_101,
    "item_properties_part1.csv": 10_999_999,
    "item_properties_part2.csv": 9_275_903,
    "category_tree.csv": 1_669,
}


def has_kaggle_credentials() -> tuple[bool, str]:
    """Check whether Kaggle API credentials exist via env vars or ~/.kaggle files."""
    if os.getenv("KAGGLE_API_TOKEN"):
        return True, "KAGGLE_API_TOKEN environment variable"
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True, "KAGGLE_USERNAME and KAGGLE_KEY environment variables"

    config_dir = Path(os.getenv("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
    for fname in ("kaggle.json", "credentials.json", "access_token", "oauth_token"):
        candidate = config_dir / fname
        if candidate.is_file() and candidate.stat().st_size > 0:
            return True, str(candidate)
    return False, str(config_dir)


def count_data_rows(csv_path: Path) -> int:
    """Stream-count data rows (excluding header) in constant memory."""
    line_count = 0
    with csv_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            line_count += chunk.count(b"\n")
    return max(0, line_count - 1)


def validate_raw_csvs(raw_dir: Path, strict_counts: bool = False) -> dict[str, int]:
    """Validate presence, non-emptiness, exact CSV headers, and optional exact row counts."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    observed_counts: dict[str, int] = {}
    for filename, expected_header in EXPECTED_FILES.items():
        fpath = raw_dir / filename
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing required RetailRocket CSV: {fpath}")
        if fpath.stat().st_size == 0:
            raise ValueError(f"RetailRocket CSV is empty (0 bytes): {fpath}")

        with fpath.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            try:
                header = [col.strip() for col in next(reader)]
            except StopIteration as exc:
                raise ValueError(f"CSV has no header row: {fpath}") from exc

        if header != expected_header:
            raise ValueError(
                f"Header mismatch in {filename}: expected {expected_header}, got {header}"
            )

        rows = count_data_rows(fpath)
        if rows <= 0:
            raise ValueError(f"CSV contains header only (0 data rows): {fpath}")
        observed_counts[filename] = rows

        ref_rows = EXPECTED_ROW_COUNTS[filename]
        if strict_counts and rows != ref_rows:
            raise ValueError(
                f"Row count mismatch in {filename}: expected {ref_rows:,}, got {rows:,}"
            )

    return observed_counts


def download_dataset(raw_dir: Path, force: bool = False) -> None:
    """Download and unzip RetailRocket CSVs using the Kaggle CLI inside the active venv."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    all_present = all((raw_dir / name).is_file() for name in EXPECTED_FILES)
    if all_present and not force:
        print(f"All 4 RetailRocket CSVs already exist in {raw_dir}. Skipping download.")
        return

    ok, source = has_kaggle_credentials()
    if not ok:
        raise RuntimeError(
            "Kaggle credentials not found. Checked KAGGLE_API_TOKEN, "
            "KAGGLE_USERNAME/KAGGLE_KEY, and files under "
            f"{source} (kaggle.json / credentials.json / access_token). "
            "Either configure Kaggle credentials or manually download "
            "ecommerce-dataset.zip from "
            "https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset "
            'and run: Expand-Archive -Path "$env:USERPROFILE\\Downloads\\ecommerce-dataset.zip" '
            f'-DestinationPath "{raw_dir}" -Force'
        )

    try:
        import six  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "The 'kaggle' package requires 'six' at runtime. Install it via: uv add six"
        ) from exc

    print(f"Downloading {DATASET_SLUG} into {raw_dir} (auth: {source}).")
    cmd = [
        sys.executable,
        "-m",
        "kaggle.cli",
        "datasets",
        "download",
        "-d",
        DATASET_SLUG,
        "-p",
        str(raw_dir),
        "--unzip",
    ]
    if force:
        cmd.append("--force")
    subprocess.run(cmd, check=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Acquire and validate RetailRocket CSVs.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.getenv("RETAILROCKET_DATA_DIR", "data/raw")),
        help="Directory holding raw RetailRocket CSVs (default: data/raw).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download dataset via Kaggle CLI if missing (or with --force).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if CSVs already exist.",
    )
    parser.add_argument(
        "--validate-only",
        "--verify-only",
        dest="validate_only",
        action="store_true",
        help="Only validate existing CSV files without downloading.",
    )
    parser.add_argument(
        "--strict-counts",
        action="store_true",
        help="Fail if CSV row counts do not match official RetailRocket counts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    if args.download and not args.validate_only:
        download_dataset(args.raw_dir, force=args.force)

    counts = validate_raw_csvs(args.raw_dir, strict_counts=args.strict_counts)
    print("Validated RetailRocket CSVs:")
    for fname, count in counts.items():
        ref = EXPECTED_ROW_COUNTS[fname]
        print(f"  - {fname}: {count:,} rows (official reference: {ref:,})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
