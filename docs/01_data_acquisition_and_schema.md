[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 00 Prerequisites & Git Setup](00_prerequisites_and_git_setup.md) | [02 Funnel & Cohort Analytics →](02_funnel_and_cohort_analytics.md)

# Milestone 1 — Data Acquisition, DuckDB Extraction & Parquet Schema

> **Project:** Two-Stage E-Commerce Recommender & Business Tradeoff Audit (`ECommerce-Recommender-Audit`)  
> **Milestone:** M1 (RetailRocket Acquisition, DuckDB Streaming ETL, Parquet Schema & Price/Margin Proxy)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware/RAM Budget:** Windows 11 · Intel Core i7-10510U (4C/8T, CPU-only) · 15.8 GB RAM (`<= 1.5 GB` DuckDB `1400MB` memory cap)  
> **Outputs:** `data/raw/*.csv` (gitignored), `data/processed/{events,category_tree,items_enriched}.parquet` (gitignored), `src/data/{__init__,acquire,prepare}.py` (tracked)

---

## Goal & Milestone 1 Checklist

**Goal:** Configure Kaggle authentication safely on Windows 11, acquire and validate all 4 raw RetailRocket CSVs (`2,756,101` events, `20,275,902` item-property rows, `1,669` category-tree rows), and stream them through DuckDB (`1400MB` cap, `4` threads, `UTC` timezone) into three strictly typed, zstd-compressed Parquet tables with a transparent `property == '790'` price and scenario margin proxy.

- [ ] Verify Milestone 0 prerequisites (`.venv`, `.env`, `uv`, `src/` directory layout).
- [ ] Verify or install the `six` runtime dependency required by `kaggle 2.2.5` (`uv add six` + import check).
- [ ] Configure Kaggle credentials (`kaggle.json` or PowerShell environment variables) or complete the manual browser ZIP fallback.
- [ ] Create `src/__init__.py` (guarded), `src/data/__init__.py`, `src/data/acquire.py`, and `src/data/prepare.py` in UTF-8 without BOM.
- [ ] Run `uv run python -m src.data.acquire` with `--strict-counts` to verify all 4 CSV schemas and official row counts.
- [ ] Run `uv run python -m src.data.prepare` and verify exact Parquet schemas, UTC timestamps, bounds, and `uv run ruff check src/data`.
- [ ] Verify `.gitignore` excludes `data/raw/` and `data/processed/`, then commit and push Milestone 1 to GitHub (`origin/main`).

---

## Prerequisites (Complete Before Running Any Step)

Complete all three prerequisite checks in **Windows PowerShell 5.1** before writing or running Milestone 1 scripts.

### 1. Verify Milestone 0 Workspace, `.venv`, and `.env`

Confirm you are in the project root, `.venv` and `.env` exist from Milestone 0, and `data\raw` / `data\processed` / `src\data` directories exist:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "Missing .venv. Run 'uv sync --group dev' from Milestone 0 first." }
if (-not (Test-Path ".env")) { throw "Missing .env. Copy .env.example to .env from Milestone 0 first." }
New-Item -ItemType Directory -Force -Path "src\data", "data\raw", "data\processed" | Out-Null
uv run python -c "import duckdb, pandas, numpy, pyarrow, dotenv; print('M1_BASE_IMPORTS_OK')"
```

### 2. Verify or Install `six` Required by `kaggle 2.2.5`

`kaggle 2.2.5` imports `six` inside `kaggle/models/upload_file.py`, even though the `kaggle` wheel omits `six` from its declared metadata. While `pyproject.toml` includes `"six>=1.16.0"`, run `uv add six` and verify the import explicitly so `kaggle.cli` never fails with `ModuleNotFoundError: No module named 'six'`:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv add six
if ($LASTEXITCODE -ne 0) { throw "uv add six failed" }
uv run python -c "import six, kaggle; print('Kaggle CLI ready')"
```

*(Note: Because importing `kaggle` runs `KaggleApi().authenticate()`, you may see an informational auth notice if you have not yet configured credentials in Step 3 below; the command will still exit `0` and print `Kaggle CLI ready`.)*

### 3. Configure Kaggle Credentials (Choose Option A, B, or C)

The RetailRocket dataset (`retailrocket/ecommerce-dataset`) is hosted on Kaggle (~305 MB compressed ZIP, ~1.5 GB uncompressed CSVs). Choose **one** of the following three acquisition paths:

#### Option A — Recommended: `%USERPROFILE%\.kaggle\kaggle.json`
1. Sign in to Kaggle in your browser and open `https://www.kaggle.com/settings`.
2. Under **API**, click **Create New Token** to download `kaggle.json` into your `Downloads` folder.
3. Move `kaggle.json` into `%USERPROFILE%\.kaggle\kaggle.json` (never place `kaggle.json` inside the repository folder):

```powershell
New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.kaggle" | Out-Null
Move-Item -Path "$env:USERPROFILE\Downloads\kaggle.json" -Destination "$env:USERPROFILE\.kaggle\kaggle.json" -Force
Test-Path "$env:USERPROFILE\.kaggle\kaggle.json"
```

#### Option B — PowerShell Session Environment Variables
If you prefer ephemeral session credentials instead of a file on disk, set either the legacy username/key pair or the Kaggle 2.x API token in your current PowerShell 5.1 session:

```powershell
# Legacy Kaggle username + API key:
$env:KAGGLE_USERNAME = "your_kaggle_username"
$env:KAGGLE_KEY = "your_kaggle_key"

# Or Kaggle 2.x single API token (alternative):
# $env:KAGGLE_API_TOKEN = "your_kaggle_api_token"
```

#### Option C — Manual Browser Download Fallback (Zero CLI Auth Required)
If Kaggle CLI authentication is unavailable or blocked on your network:
1. Open `https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset` in your browser and click **Download** (`ecommerce-dataset.zip`, ~305 MB).
2. Extract the archive into `data\raw` using PowerShell 5.1 `Expand-Archive`:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
New-Item -ItemType Directory -Force -Path "data\raw" | Out-Null
Expand-Archive -Path "$env:USERPROFILE\Downloads\ecommerce-dataset.zip" -DestinationPath "data\raw" -Force
Get-ChildItem "data\raw\*.csv" | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length / 1MB, 2)}}
```

*(Note: Never use bare `curl -L` in Windows PowerShell 5.1 because `curl` is an alias for `Invoke-WebRequest`; Kaggle dataset downloads also require an authenticated session, so Option A, B, or C is required.)*

---

## Exact Raw CSV Schemas & Verified RetailRocket Counts

All four files under `data/raw/` must match these exact headers and official dataset counts:

| Raw File | Verified Row Count | Key Breakdown | Exact CSV Columns & Raw Types |
|---|---:|---|---|
| `events.csv` | `2,756,101` | `2,664,312` `view`, `69,332` `addtocart`, `22,457` `transaction`; `1,407,580` unique visitors | `timestamp` (int64 Unix ms), `visitorid` (int64), `event` (str), `itemid` (int64), `transactionid` (nullable int64) |
| `item_properties_part1.csv` | `10,999,999` | Snapshot rows part 1 | `timestamp` (int64 Unix ms), `itemid` (int64), `property` (str), `value` (str) |
| `item_properties_part2.csv` | `9,275,903` | `20,275,902` combined property rows across `~417,053` items | `timestamp` (int64 Unix ms), `itemid` (int64), `property` (str), `value` (str) |
| `category_tree.csv` | `1,669` | Category hierarchy (`categoryid -> parentid`) | `categoryid` (int64), `parentid` (nullable int64) |

---

## Exact Target Parquet Schemas (`data/processed/`)

Milestone 1 produces three zstd-compressed Parquet files consumed across Milestones 2, 3, and 4:

### 1. `data/processed/events.parquet`
| Column | Arrow / Parquet Type | Nullability | Notes |
|---|---|---|---|
| `timestamp_ms` | `int64` | `False` | Original Unix epoch milliseconds |
| `event_ts` | `timestamp[ms, tz=UTC]` | `False` | Converted with `SET TimeZone='UTC'` + `pc.cast(col, pa.timestamp("ms", tz="UTC"))` |
| `visitorid` | `int64` | `False` | Unique visitor identifier |
| `event` | `string` | `False` | Filtered to `'view'`, `'addtocart'`, `'transaction'` |
| `itemid` | `int64` | `False` | Catalog item identifier |
| `transactionid` | `int64` (`Int64` in Pandas) | `True` | Populated only for `'transaction'` events |

### 2. `data/processed/category_tree.parquet`
| Column | Arrow / Parquet Type | Nullability | Notes |
|---|---|---|---|
| `categoryid` | `int64` | `False` | Category identifier |
| `parentid` | `int64` (`Int64` in Pandas) | `True` | Immediate parent category (`NULL` at roots) |
| `root_categoryid` | `int64` | `False` | Cycle-safe deterministic root category ID |

### 3. `data/processed/items_enriched.parquet`
| Column | Arrow / Parquet Type | Nullability | Notes |
|---|---|---|---|
| `itemid` | `int64` | `False` | Union of distinct `itemid` from `item_properties` and `events.csv` |
| `categoryid` | `int64` (`Int64` in Pandas) | `True` | Latest numeric `property == 'categoryid'`, fallback `-1` |
| `root_categoryid` | `int64` | `False` | Mapped via `category_tree.parquet`, fallback `-1` |
| `available` | `int8` | `False` | Latest `property == 'available'` in `{0, 1}`, fallback `1` |
| `price_proxy` | `float32` | `False` | Latest `property == '790'` (`n`-prefix stripped, finite `> 0`), category -> root -> global median fallback, clamped `> 0.01` |
| `price_tier` | `string` | `False` | Quartile bucket (`'budget'`, `'mid'`, `'premium'`, `'luxury'`) over `price_proxy` percentile rank |
| `margin_rate` | `float32` | `False` | Deterministic scenario assumption in `[0.18, 0.42]` mapped from `price_tier` and `root_categoryid` |
| `expected_unit_margin` | `float32` | `False` | Computed as `price_proxy * margin_rate` |

> **Transparent Price & Margin Proxy Disclosure:** RetailRocket anonymizes item attributes and does not include wholesale cost of goods sold (COGS) or true gross margin rates. `property == '790'` is parsed as a relative `price_proxy` (`n`-prefixed numeric values), and `margin_rate` (`0.18` through `0.42` across `budget`/`mid`/`premium`/`luxury` tiers with a deterministic `root_categoryid` adjustment) is an explicit commercial scenario assumption used solely to evaluate CTR vs. expected margin tradeoffs in Milestone 4.

---

## Step-by-Step Implementation (UTF-8 Without BOM)

Every file below is written in Windows PowerShell 5.1 using `(Join-Path $PWD "<path>")` and `[System.Text.UTF8Encoding]::new($false)` so zero UTF-8 BOM (`EF BB BF`) bytes are injected and `[Environment]::CurrentDirectory` mismatches never occur.

### Step 1 — Ensure `src/__init__.py` and Write `src/data/__init__.py`

First ensure the top-level package marker `src/__init__.py` exists (non-destructively) and create `src/data/__init__.py`.

**Target file:** `src/data/__init__.py`

```python
"""Data acquisition and DuckDB/Parquet preparation modules for RetailRocket."""

__all__ = ["acquire", "prepare"]
```

Write both markers via Windows PowerShell 5.1:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)

$srcInit = Join-Path $PWD "src\__init__.py"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $srcInit) | Out-Null
if (-not (Test-Path $srcInit)) {
    [System.IO.File]::WriteAllText($srcInit, "", $utf8NoBom)
}

$dataInit = Join-Path $PWD "src\data\__init__.py"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dataInit) | Out-Null
$dataInitCode = @'
"""Data acquisition and DuckDB/Parquet preparation modules for RetailRocket."""

__all__ = ["acquire", "prepare"]
'@
[System.IO.File]::WriteAllText($dataInit, $dataInitCode + "`n", $utf8NoBom)
```

### Step 2 — Create `src/data/acquire.py`

`src/data/acquire.py` keeps `kaggle` lazy-imported inside `download_dataset()` so `--validate-only` (or `--verify-only`) never triggers Kaggle authentication banners or `six` import side effects when validating manually extracted CSVs.

**Target file:** `src/data/acquire.py`

```python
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
    for fname in ("kaggle.json", "access_token", "oauth_token"):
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
            f"{source} (kaggle.json / access_token). "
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
```

Write `src/data/acquire.py` in UTF-8 without BOM:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\data\acquire.py"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
$code = @'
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
    for fname in ("kaggle.json", "access_token", "oauth_token"):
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
            f"{source} (kaggle.json / access_token). "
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
'@
[System.IO.File]::WriteAllText($outPath, $code + "`n", [System.Text.UTF8Encoding]::new($false))
```

### Step 3 — Run Acquisition & Strict CSV Validation

If using Kaggle CLI (Option A or B):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.data.acquire --download --strict-counts
```

If using the manual browser ZIP fallback (Option C, after running `Expand-Archive`):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.data.acquire --validate-only --strict-counts
```

**Expected Verification Check:**
- Exits `0` and prints all 4 CSVs matching their exact official reference counts (`events.csv: 2,756,101`, `item_properties_part1.csv: 10,999,999`, `item_properties_part2.csv: 9,275,903`, `category_tree.csv: 1,669`).

### Step 4 — Create `src/data/prepare.py`

`src/data/prepare.py` enforces strict memory and type discipline:
- Configures DuckDB with `SET memory_limit='1400MB'; SET threads=4; SET TimeZone='UTC'; SET preserve_insertion_order=false;`.
- Streams `events.csv` in `250,000`-row Arrow batches (`to_arrow_reader` with `fetch_arrow_reader` fallback) and casts `event_ts` to `timestamp[ms, tz=UTC]` via `pyarrow.compute.cast`.
- Resolves `root_categoryid` deterministically even if `category_tree.csv` contains self-loops or cycles.
- Filters the `20,275,902` rows across `item_properties_part1.csv` and `item_properties_part2.csv` inside DuckDB to `property IN ('categoryid', 'available', '790')` using `arg_max(value, timestamp)` and `TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE)`, then joins against the union of all `itemid`s across `item_properties` and `events.csv`.
- Imputes missing `price_proxy` via `categoryid` median -> `root_categoryid` median -> global median (`> 0.01`), computes quartile `price_tier`, and assigns the explicitly disclosed deterministic scenario `margin_rate` in `[0.18, 0.42]`.

**Target file:** `src/data/prepare.py`

```python
"""DuckDB streaming extraction and Parquet preparation for RetailRocket."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dotenv import load_dotenv

EVENTS_SCHEMA = pa.schema(
    [
        pa.field("timestamp_ms", pa.int64(), nullable=False),
        pa.field("event_ts", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("visitorid", pa.int64(), nullable=False),
        pa.field("event", pa.string(), nullable=False),
        pa.field("itemid", pa.int64(), nullable=False),
        pa.field("transactionid", pa.int64(), nullable=True),
    ]
)

CATEGORY_TREE_SCHEMA = pa.schema(
    [
        pa.field("categoryid", pa.int64(), nullable=False),
        pa.field("parentid", pa.int64(), nullable=True),
        pa.field("root_categoryid", pa.int64(), nullable=False),
    ]
)

ITEMS_ENRICHED_SCHEMA = pa.schema(
    [
        pa.field("itemid", pa.int64(), nullable=False),
        pa.field("categoryid", pa.int64(), nullable=True),
        pa.field("root_categoryid", pa.int64(), nullable=False),
        pa.field("available", pa.int8(), nullable=False),
        pa.field("price_proxy", pa.float32(), nullable=False),
        pa.field("price_tier", pa.string(), nullable=False),
        pa.field("margin_rate", pa.float32(), nullable=False),
        pa.field("expected_unit_margin", pa.float32(), nullable=False),
    ]
)

# Explicit scenario proxy assumption (RetailRocket omits wholesale COGS/margins).
TIER_BASE_MARGIN: dict[str, float] = {
    "budget": 0.20,
    "mid": 0.27,
    "premium": 0.34,
    "luxury": 0.40,
}


def create_connection(
    memory_limit: str = "1400MB",
    threads: int = 4,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection capped below 1.5 GB RAM."""
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}';")
    con.execute(f"SET threads={int(threads)};")
    con.execute("SET TimeZone='UTC';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def build_events_parquet(
    con: duckdb.DuckDBPyConnection,
    events_csv: Path,
    out_path: Path,
    batch_size: int = 250_000,
) -> int:
    """Stream events.csv through DuckDB into events.parquet with timestamp[ms, tz=UTC]."""
    sql = f"""
    SELECT
        CAST(timestamp AS BIGINT) AS timestamp_ms,
        CAST(epoch_ms(CAST(timestamp AS BIGINT)) AS TIMESTAMPTZ) AS event_ts,
        CAST(visitorid AS BIGINT) AS visitorid,
        CAST(event AS VARCHAR) AS event,
        CAST(itemid AS BIGINT) AS itemid,
        TRY_CAST(NULLIF(TRIM(transactionid), '') AS BIGINT) AS transactionid
    FROM read_csv(
        '{events_csv.as_posix()}',
        header=true,
        delim=',',
        columns={{
            'timestamp': 'BIGINT',
            'visitorid': 'BIGINT',
            'event': 'VARCHAR',
            'itemid': 'BIGINT',
            'transactionid': 'VARCHAR'
        }}
    )
    WHERE event IN ('view', 'addtocart', 'transaction')
    """
    rel = con.sql(sql)
    reader = (
        rel.to_arrow_reader(batch_size=batch_size)
        if hasattr(rel, "to_arrow_reader")
        else rel.fetch_arrow_reader(batch_size=batch_size)
    )
    total_rows = 0
    with pq.ParquetWriter(out_path, schema=EVENTS_SCHEMA, compression="zstd") as writer:
        for batch in reader:
            out_batch = pa.RecordBatch.from_arrays(
                [
                    pc.cast(batch.column("timestamp_ms"), pa.int64()),
                    pc.cast(batch.column("event_ts"), pa.timestamp("ms", tz="UTC")),
                    pc.cast(batch.column("visitorid"), pa.int64()),
                    pc.cast(batch.column("event"), pa.string()),
                    pc.cast(batch.column("itemid"), pa.int64()),
                    pc.cast(batch.column("transactionid"), pa.int64()),
                ],
                schema=EVENTS_SCHEMA,
            )
            writer.write_batch(out_batch)
            total_rows += out_batch.num_rows
    return total_rows


def resolve_root_categories(cat_df: pd.DataFrame) -> pd.DataFrame:
    """Resolve root_categoryid for each categoryid in a cycle-safe, deterministic manner."""
    parent_map: dict[int, int | None] = {
        int(cid): (None if pd.isna(pid) else int(pid))
        for cid, pid in zip(cat_df["categoryid"], cat_df["parentid"])
    }

    def _resolve(cat_id: int) -> int:
        curr = cat_id
        path: list[int] = [curr]
        seen: set[int] = {curr}
        while True:
            parent = parent_map.get(curr)
            if parent is None or parent == curr:
                return curr
            if parent in seen:
                cycle_start = path.index(parent)
                return min(path[cycle_start:])
            if parent not in parent_map:
                return parent
            seen.add(parent)
            path.append(parent)
            curr = parent

    out = cat_df.copy()
    out["categoryid"] = out["categoryid"].astype("int64")
    out["parentid"] = out["parentid"].astype("Int64")
    out["root_categoryid"] = pd.Series(
        [_resolve(int(cid)) for cid in out["categoryid"]],
        dtype="int64",
    )
    return out


def build_category_tree_parquet(
    con: duckdb.DuckDBPyConnection,
    category_csv: Path,
    out_path: Path,
) -> pd.DataFrame:
    """Load category_tree.csv, resolve root categories safely, and write Parquet."""
    sql = f"""
    SELECT
        CAST(categoryid AS BIGINT) AS categoryid,
        TRY_CAST(NULLIF(TRIM(parentid), '') AS BIGINT) AS parentid
    FROM read_csv(
        '{category_csv.as_posix()}',
        header=true,
        delim=',',
        columns={{'categoryid': 'BIGINT', 'parentid': 'VARCHAR'}}
    )
    """
    raw_df = con.sql(sql).df()
    cat_df = resolve_root_categories(raw_df)
    table = pa.Table.from_pandas(cat_df, schema=CATEGORY_TREE_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return cat_df


def build_items_enriched_parquet(
    con: duckdb.DuckDBPyConnection,
    part1_csv: Path,
    part2_csv: Path,
    events_csv: Path,
    cat_df: pd.DataFrame,
    out_path: Path,
) -> int:
    """Stream 20.28M item_properties rows via DuckDB and enrich with price/margin proxies."""
    p1 = part1_csv.as_posix()
    p2 = part2_csv.as_posix()
    ev = events_csv.as_posix()

    sql = f"""
    WITH all_items AS (
        SELECT DISTINCT CAST(itemid AS BIGINT) AS itemid
        FROM read_csv(
            ['{p1}', '{p2}'],
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'itemid': 'BIGINT',
                'property': 'VARCHAR',
                'value': 'VARCHAR'
            }}
        )
        UNION
        SELECT DISTINCT CAST(itemid AS BIGINT) AS itemid
        FROM read_csv(
            '{ev}',
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'visitorid': 'BIGINT',
                'event': 'VARCHAR',
                'itemid': 'BIGINT',
                'transactionid': 'VARCHAR'
            }}
        )
    ),
    filtered_props AS (
        SELECT
            CAST(timestamp AS BIGINT) AS timestamp,
            CAST(itemid AS BIGINT) AS itemid,
            CAST(property AS VARCHAR) AS property,
            CAST(value AS VARCHAR) AS value
        FROM read_csv(
            ['{p1}', '{p2}'],
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'itemid': 'BIGINT',
                'property': 'VARCHAR',
                'value': 'VARCHAR'
            }}
        )
        WHERE property IN ('categoryid', 'available', '790')
    ),
    latest_props AS (
        SELECT
            itemid,
            arg_max(TRY_CAST(NULLIF(TRIM(value), '') AS BIGINT), timestamp)
                FILTER (
                    WHERE property = 'categoryid'
                    AND TRY_CAST(NULLIF(TRIM(value), '') AS BIGINT) IS NOT NULL
                ) AS raw_categoryid,
            arg_max(TRY_CAST(NULLIF(TRIM(value), '') AS TINYINT), timestamp)
                FILTER (
                    WHERE property = 'available'
                    AND TRY_CAST(NULLIF(TRIM(value), '') AS TINYINT) IN (0, 1)
                ) AS raw_available,
            arg_max(TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE), timestamp)
                FILTER (
                    WHERE property = '790'
                    AND TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE) IS NOT NULL
                    AND isfinite(TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE))
                    AND TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE) > 0
                ) AS raw_price
        FROM filtered_props
        GROUP BY itemid
    )
    SELECT
        a.itemid,
        COALESCE(lp.raw_categoryid, -1)::BIGINT AS categoryid,
        COALESCE(lp.raw_available, 1)::TINYINT AS available,
        lp.raw_price::DOUBLE AS raw_price
    FROM all_items a
    LEFT JOIN latest_props lp ON a.itemid = lp.itemid
    """

    items_df = con.sql(sql).df()
    root_lookup = dict(
        zip(cat_df["categoryid"].astype(int), cat_df["root_categoryid"].astype(int))
    )

    items_df["itemid"] = items_df["itemid"].astype("int64")
    items_df["categoryid"] = items_df["categoryid"].astype("Int64")
    items_df["root_categoryid"] = (
        items_df["categoryid"]
        .map(lambda c: root_lookup.get(int(c), -1) if pd.notna(c) and int(c) != -1 else -1)
        .astype("int64")
    )
    items_df["available"] = items_df["available"].astype("int8")

    valid_prices = items_df["raw_price"].where(
        np.isfinite(items_df["raw_price"]) & (items_df["raw_price"] > 0)
    )
    cat_medians = valid_prices.groupby(items_df["categoryid"]).transform("median")
    root_medians = valid_prices.groupby(items_df["root_categoryid"]).transform("median")
    global_median = float(valid_prices.median()) if valid_prices.notna().any() else 1000.0
    if not np.isfinite(global_median) or global_median <= 0.01:
        global_median = 1000.0

    filled = valid_prices.copy()
    mask_cat = filled.isna() & (items_df["categoryid"] != -1) & cat_medians.notna()
    filled = filled.where(~mask_cat, cat_medians)
    mask_root = filled.isna() & (items_df["root_categoryid"] != -1) & root_medians.notna()
    filled = filled.where(~mask_root, root_medians)
    filled = filled.fillna(global_median)

    items_df["price_proxy"] = np.maximum(filled.to_numpy(dtype=np.float64), 0.02).astype(
        np.float32
    )

    pct_rank = items_df["price_proxy"].rank(method="first", pct=True)
    items_df["price_tier"] = pd.cut(
        pct_rank,
        bins=[0.0, 0.25, 0.50, 0.75, 1.0],
        labels=["budget", "mid", "premium", "luxury"],
        include_lowest=True,
    ).astype("string")

    # Deterministic scenario margin assumption in [0.18, 0.42]
    base_margin = items_df["price_tier"].map(TIER_BASE_MARGIN).astype(np.float64)
    root_arr = items_df["root_categoryid"].to_numpy()
    cat_adj = np.where(root_arr >= 0, ((np.abs(root_arr) % 5) - 2) * 0.01, 0.0)
    items_df["margin_rate"] = np.clip(base_margin + cat_adj, 0.18, 0.42).astype(np.float32)
    items_df["expected_unit_margin"] = (
        items_df["price_proxy"] * items_df["margin_rate"]
    ).astype(np.float32)

    items_df = (
        items_df.drop(columns=["raw_price"])
        .sort_values("itemid")
        .reset_index(drop=True)
    )
    table = pa.Table.from_pandas(items_df, schema=ITEMS_ENRICHED_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return len(items_df)


def prepare_all(
    raw_dir: Path,
    processed_dir: Path,
    memory_limit: str = "1400MB",
    threads: int = 4,
) -> dict[str, int]:
    """Run all three DuckDB extraction steps and return output row counts."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    events_csv = raw_dir / "events.csv"
    part1_csv = raw_dir / "item_properties_part1.csv"
    part2_csv = raw_dir / "item_properties_part2.csv"
    category_csv = raw_dir / "category_tree.csv"

    con = create_connection(memory_limit=memory_limit, threads=threads)
    try:
        n_events = build_events_parquet(con, events_csv, processed_dir / "events.parquet")
        gc.collect()

        cat_df = build_category_tree_parquet(
            con, category_csv, processed_dir / "category_tree.parquet"
        )
        n_cats = len(cat_df)
        gc.collect()

        n_items = build_items_enriched_parquet(
            con,
            part1_csv,
            part2_csv,
            events_csv,
            cat_df,
            processed_dir / "items_enriched.parquet",
        )
        gc.collect()
    finally:
        con.close()

    return {
        "events": n_events,
        "categories": n_cats,
        "items": n_items,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare compressed Parquet datasets from raw RetailRocket CSVs."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.getenv("RETAILROCKET_DATA_DIR", "data/raw")),
        help="Input directory with raw RetailRocket CSVs.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
        help="Output directory for processed Parquet files.",
    )
    parser.add_argument(
        "--memory-limit",
        default="1400MB",
        help="DuckDB memory_limit setting (default: 1400MB).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.getenv("N_THREADS", "4")),
        help="DuckDB worker threads (default: N_THREADS or 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    counts = prepare_all(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )
    print(
        f"Prepared Parquet outputs in {args.processed_dir}: "
        f"events={counts['events']:,}, categories={counts['categories']:,}, "
        f"items={counts['items']:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Write `src/data/prepare.py` in UTF-8 without BOM:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\data\prepare.py"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
$code = @'
"""DuckDB streaming extraction and Parquet preparation for RetailRocket."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dotenv import load_dotenv

EVENTS_SCHEMA = pa.schema(
    [
        pa.field("timestamp_ms", pa.int64(), nullable=False),
        pa.field("event_ts", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("visitorid", pa.int64(), nullable=False),
        pa.field("event", pa.string(), nullable=False),
        pa.field("itemid", pa.int64(), nullable=False),
        pa.field("transactionid", pa.int64(), nullable=True),
    ]
)

CATEGORY_TREE_SCHEMA = pa.schema(
    [
        pa.field("categoryid", pa.int64(), nullable=False),
        pa.field("parentid", pa.int64(), nullable=True),
        pa.field("root_categoryid", pa.int64(), nullable=False),
    ]
)

ITEMS_ENRICHED_SCHEMA = pa.schema(
    [
        pa.field("itemid", pa.int64(), nullable=False),
        pa.field("categoryid", pa.int64(), nullable=True),
        pa.field("root_categoryid", pa.int64(), nullable=False),
        pa.field("available", pa.int8(), nullable=False),
        pa.field("price_proxy", pa.float32(), nullable=False),
        pa.field("price_tier", pa.string(), nullable=False),
        pa.field("margin_rate", pa.float32(), nullable=False),
        pa.field("expected_unit_margin", pa.float32(), nullable=False),
    ]
)

# Explicit scenario proxy assumption (RetailRocket omits wholesale COGS/margins).
TIER_BASE_MARGIN: dict[str, float] = {
    "budget": 0.20,
    "mid": 0.27,
    "premium": 0.34,
    "luxury": 0.40,
}


def create_connection(
    memory_limit: str = "1400MB",
    threads: int = 4,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection capped below 1.5 GB RAM."""
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}';")
    con.execute(f"SET threads={int(threads)};")
    con.execute("SET TimeZone='UTC';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def build_events_parquet(
    con: duckdb.DuckDBPyConnection,
    events_csv: Path,
    out_path: Path,
    batch_size: int = 250_000,
) -> int:
    """Stream events.csv through DuckDB into events.parquet with timestamp[ms, tz=UTC]."""
    sql = f"""
    SELECT
        CAST(timestamp AS BIGINT) AS timestamp_ms,
        CAST(epoch_ms(CAST(timestamp AS BIGINT)) AS TIMESTAMPTZ) AS event_ts,
        CAST(visitorid AS BIGINT) AS visitorid,
        CAST(event AS VARCHAR) AS event,
        CAST(itemid AS BIGINT) AS itemid,
        TRY_CAST(NULLIF(TRIM(transactionid), '') AS BIGINT) AS transactionid
    FROM read_csv(
        '{events_csv.as_posix()}',
        header=true,
        delim=',',
        columns={{
            'timestamp': 'BIGINT',
            'visitorid': 'BIGINT',
            'event': 'VARCHAR',
            'itemid': 'BIGINT',
            'transactionid': 'VARCHAR'
        }}
    )
    WHERE event IN ('view', 'addtocart', 'transaction')
    """
    rel = con.sql(sql)
    reader = (
        rel.to_arrow_reader(batch_size=batch_size)
        if hasattr(rel, "to_arrow_reader")
        else rel.fetch_arrow_reader(batch_size=batch_size)
    )
    total_rows = 0
    with pq.ParquetWriter(out_path, schema=EVENTS_SCHEMA, compression="zstd") as writer:
        for batch in reader:
            out_batch = pa.RecordBatch.from_arrays(
                [
                    pc.cast(batch.column("timestamp_ms"), pa.int64()),
                    pc.cast(batch.column("event_ts"), pa.timestamp("ms", tz="UTC")),
                    pc.cast(batch.column("visitorid"), pa.int64()),
                    pc.cast(batch.column("event"), pa.string()),
                    pc.cast(batch.column("itemid"), pa.int64()),
                    pc.cast(batch.column("transactionid"), pa.int64()),
                ],
                schema=EVENTS_SCHEMA,
            )
            writer.write_batch(out_batch)
            total_rows += out_batch.num_rows
    return total_rows


def resolve_root_categories(cat_df: pd.DataFrame) -> pd.DataFrame:
    """Resolve root_categoryid for each categoryid in a cycle-safe, deterministic manner."""
    parent_map: dict[int, int | None] = {
        int(cid): (None if pd.isna(pid) else int(pid))
        for cid, pid in zip(cat_df["categoryid"], cat_df["parentid"])
    }

    def _resolve(cat_id: int) -> int:
        curr = cat_id
        path: list[int] = [curr]
        seen: set[int] = {curr}
        while True:
            parent = parent_map.get(curr)
            if parent is None or parent == curr:
                return curr
            if parent in seen:
                cycle_start = path.index(parent)
                return min(path[cycle_start:])
            if parent not in parent_map:
                return parent
            seen.add(parent)
            path.append(parent)
            curr = parent

    out = cat_df.copy()
    out["categoryid"] = out["categoryid"].astype("int64")
    out["parentid"] = out["parentid"].astype("Int64")
    out["root_categoryid"] = pd.Series(
        [_resolve(int(cid)) for cid in out["categoryid"]],
        dtype="int64",
    )
    return out


def build_category_tree_parquet(
    con: duckdb.DuckDBPyConnection,
    category_csv: Path,
    out_path: Path,
) -> pd.DataFrame:
    """Load category_tree.csv, resolve root categories safely, and write Parquet."""
    sql = f"""
    SELECT
        CAST(categoryid AS BIGINT) AS categoryid,
        TRY_CAST(NULLIF(TRIM(parentid), '') AS BIGINT) AS parentid
    FROM read_csv(
        '{category_csv.as_posix()}',
        header=true,
        delim=',',
        columns={{'categoryid': 'BIGINT', 'parentid': 'VARCHAR'}}
    )
    """
    raw_df = con.sql(sql).df()
    cat_df = resolve_root_categories(raw_df)
    table = pa.Table.from_pandas(cat_df, schema=CATEGORY_TREE_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return cat_df


def build_items_enriched_parquet(
    con: duckdb.DuckDBPyConnection,
    part1_csv: Path,
    part2_csv: Path,
    events_csv: Path,
    cat_df: pd.DataFrame,
    out_path: Path,
) -> int:
    """Stream 20.28M item_properties rows via DuckDB and enrich with price/margin proxies."""
    p1 = part1_csv.as_posix()
    p2 = part2_csv.as_posix()
    ev = events_csv.as_posix()

    sql = f"""
    WITH all_items AS (
        SELECT DISTINCT CAST(itemid AS BIGINT) AS itemid
        FROM read_csv(
            ['{p1}', '{p2}'],
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'itemid': 'BIGINT',
                'property': 'VARCHAR',
                'value': 'VARCHAR'
            }}
        )
        UNION
        SELECT DISTINCT CAST(itemid AS BIGINT) AS itemid
        FROM read_csv(
            '{ev}',
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'visitorid': 'BIGINT',
                'event': 'VARCHAR',
                'itemid': 'BIGINT',
                'transactionid': 'VARCHAR'
            }}
        )
    ),
    filtered_props AS (
        SELECT
            CAST(timestamp AS BIGINT) AS timestamp,
            CAST(itemid AS BIGINT) AS itemid,
            CAST(property AS VARCHAR) AS property,
            CAST(value AS VARCHAR) AS value
        FROM read_csv(
            ['{p1}', '{p2}'],
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'itemid': 'BIGINT',
                'property': 'VARCHAR',
                'value': 'VARCHAR'
            }}
        )
        WHERE property IN ('categoryid', 'available', '790')
    ),
    latest_props AS (
        SELECT
            itemid,
            arg_max(TRY_CAST(NULLIF(TRIM(value), '') AS BIGINT), timestamp)
                FILTER (
                    WHERE property = 'categoryid'
                    AND TRY_CAST(NULLIF(TRIM(value), '') AS BIGINT) IS NOT NULL
                ) AS raw_categoryid,
            arg_max(TRY_CAST(NULLIF(TRIM(value), '') AS TINYINT), timestamp)
                FILTER (
                    WHERE property = 'available'
                    AND TRY_CAST(NULLIF(TRIM(value), '') AS TINYINT) IN (0, 1)
                ) AS raw_available,
            arg_max(TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE), timestamp)
                FILTER (
                    WHERE property = '790'
                    AND TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE) IS NOT NULL
                    AND isfinite(TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE))
                    AND TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE) > 0
                ) AS raw_price
        FROM filtered_props
        GROUP BY itemid
    )
    SELECT
        a.itemid,
        COALESCE(lp.raw_categoryid, -1)::BIGINT AS categoryid,
        COALESCE(lp.raw_available, 1)::TINYINT AS available,
        lp.raw_price::DOUBLE AS raw_price
    FROM all_items a
    LEFT JOIN latest_props lp ON a.itemid = lp.itemid
    """

    items_df = con.sql(sql).df()
    root_lookup = dict(
        zip(cat_df["categoryid"].astype(int), cat_df["root_categoryid"].astype(int))
    )

    items_df["itemid"] = items_df["itemid"].astype("int64")
    items_df["categoryid"] = items_df["categoryid"].astype("Int64")
    items_df["root_categoryid"] = (
        items_df["categoryid"]
        .map(lambda c: root_lookup.get(int(c), -1) if pd.notna(c) and int(c) != -1 else -1)
        .astype("int64")
    )
    items_df["available"] = items_df["available"].astype("int8")

    valid_prices = items_df["raw_price"].where(
        np.isfinite(items_df["raw_price"]) & (items_df["raw_price"] > 0)
    )
    cat_medians = valid_prices.groupby(items_df["categoryid"]).transform("median")
    root_medians = valid_prices.groupby(items_df["root_categoryid"]).transform("median")
    global_median = float(valid_prices.median()) if valid_prices.notna().any() else 1000.0
    if not np.isfinite(global_median) or global_median <= 0.01:
        global_median = 1000.0

    filled = valid_prices.copy()
    mask_cat = filled.isna() & (items_df["categoryid"] != -1) & cat_medians.notna()
    filled = filled.where(~mask_cat, cat_medians)
    mask_root = filled.isna() & (items_df["root_categoryid"] != -1) & root_medians.notna()
    filled = filled.where(~mask_root, root_medians)
    filled = filled.fillna(global_median)

    items_df["price_proxy"] = np.maximum(filled.to_numpy(dtype=np.float64), 0.02).astype(
        np.float32
    )

    pct_rank = items_df["price_proxy"].rank(method="first", pct=True)
    items_df["price_tier"] = pd.cut(
        pct_rank,
        bins=[0.0, 0.25, 0.50, 0.75, 1.0],
        labels=["budget", "mid", "premium", "luxury"],
        include_lowest=True,
    ).astype("string")

    # Deterministic scenario margin assumption in [0.18, 0.42]
    base_margin = items_df["price_tier"].map(TIER_BASE_MARGIN).astype(np.float64)
    root_arr = items_df["root_categoryid"].to_numpy()
    cat_adj = np.where(root_arr >= 0, ((np.abs(root_arr) % 5) - 2) * 0.01, 0.0)
    items_df["margin_rate"] = np.clip(base_margin + cat_adj, 0.18, 0.42).astype(np.float32)
    items_df["expected_unit_margin"] = (
        items_df["price_proxy"] * items_df["margin_rate"]
    ).astype(np.float32)

    items_df = (
        items_df.drop(columns=["raw_price"])
        .sort_values("itemid")
        .reset_index(drop=True)
    )
    table = pa.Table.from_pandas(items_df, schema=ITEMS_ENRICHED_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return len(items_df)


def prepare_all(
    raw_dir: Path,
    processed_dir: Path,
    memory_limit: str = "1400MB",
    threads: int = 4,
) -> dict[str, int]:
    """Run all three DuckDB extraction steps and return output row counts."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    events_csv = raw_dir / "events.csv"
    part1_csv = raw_dir / "item_properties_part1.csv"
    part2_csv = raw_dir / "item_properties_part2.csv"
    category_csv = raw_dir / "category_tree.csv"

    con = create_connection(memory_limit=memory_limit, threads=threads)
    try:
        n_events = build_events_parquet(con, events_csv, processed_dir / "events.parquet")
        gc.collect()

        cat_df = build_category_tree_parquet(
            con, category_csv, processed_dir / "category_tree.parquet"
        )
        n_cats = len(cat_df)
        gc.collect()

        n_items = build_items_enriched_parquet(
            con,
            part1_csv,
            part2_csv,
            events_csv,
            cat_df,
            processed_dir / "items_enriched.parquet",
        )
        gc.collect()
    finally:
        con.close()

    return {
        "events": n_events,
        "categories": n_cats,
        "items": n_items,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare compressed Parquet datasets from raw RetailRocket CSVs."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.getenv("RETAILROCKET_DATA_DIR", "data/raw")),
        help="Input directory with raw RetailRocket CSVs.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
        help="Output directory for processed Parquet files.",
    )
    parser.add_argument(
        "--memory-limit",
        default="1400MB",
        help="DuckDB memory_limit setting (default: 1400MB).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.getenv("N_THREADS", "4")),
        help="DuckDB worker threads (default: N_THREADS or 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    counts = prepare_all(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )
    print(
        f"Prepared Parquet outputs in {args.processed_dir}: "
        f"events={counts['events']:,}, categories={counts['categories']:,}, "
        f"items={counts['items']:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'@
[System.IO.File]::WriteAllText($outPath, $code + "`n", [System.Text.UTF8Encoding]::new($false))
```

### Step 5 — Execute Parquet Preparation & Verify Schemas, Bounds, and Lint

Run `prepare.py` and verify every Parquet schema, timestamp timezone (`timestamp[ms, tz=UTC]`), numeric bound, and `ruff` lint rule:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.data.prepare
if ($LASTEXITCODE -ne 0) { throw "src.data.prepare failed" }

uv run python -c "import pyarrow as pa, pyarrow.parquet as pq, pandas as pd; ev_s = pq.read_schema('data/processed/events.parquet'); assert ev_s.field('event_ts').type == pa.timestamp('ms', tz='UTC'), ev_s; ev = pd.read_parquet('data/processed/events.parquet'); cat = pd.read_parquet('data/processed/category_tree.parquet'); it = pd.read_parquet('data/processed/items_enriched.parquet'); assert len(ev) == 2756101 and len(cat) == 1669 and len(it) >= 417053; assert (it['price_proxy'] > 0.01).all(); assert it['margin_rate'].between(0.18, 0.42).all(); assert set(it['available'].unique()).issubset({0, 1}); assert it['price_proxy'].dtype == 'float32' and it['margin_rate'].dtype == 'float32'; print('PARQUET_SCHEMA_BOUNDS_OK:', len(ev), len(cat), len(it))"
if ($LASTEXITCODE -ne 0) { throw "Parquet schema verification failed" }

uv run ruff check src/data
if ($LASTEXITCODE -ne 0) { throw "ruff check src/data failed" }
```

---

## Expected Outputs & Zero-Fabrication Results Table

Static dataset baselines below are verified from RetailRocket; computed post-ETL metrics remain strictly marked `[FILL AFTER RUNNING MILESTONE 1]` until you run `src.data.prepare` locally:

| Output Artifact / Metric | Reference / Expected Contract | Observed Run Value |
|---|---|---|
| `data/raw/events.csv` | `2,756,101` rows (`2,664,312` view, `69,332` addtocart, `22,457` transaction; `1,407,580` visitors) | `[FILL AFTER RUNNING MILESTONE 1]` |
| `data/raw/item_properties_part1.csv` + `part2.csv` | `10,999,999` + `9,275,903` = `20,275,902` rows (`~417,053` items) | `[FILL AFTER RUNNING MILESTONE 1]` |
| `data/raw/category_tree.csv` | `1,669` rows | `[FILL AFTER RUNNING MILESTONE 1]` |
| `data/processed/events.parquet` | `2,756,101` rows; `event_ts` is `timestamp[ms, tz=UTC]` | `[FILL AFTER RUNNING MILESTONE 1]` |
| `data/processed/category_tree.parquet` | `1,669` rows; cycle-safe `root_categoryid` | `[FILL AFTER RUNNING MILESTONE 1]` |
| `data/processed/items_enriched.parquet` | `>= 417,053` rows; `price_proxy > 0.01` (`float32`); `margin_rate` in `[0.18, 0.42]` | `[FILL AFTER RUNNING MILESTONE 1]` |
| Peak process RSS & runtime | `<= 1.5 GB` DuckDB cap (`<= 2.5 GB` total RSS) | `[FILL AFTER RUNNING MILESTONE 1]` |

---

## Milestone 1 Definition of Done (DoD)

Run this final Milestone 1 gate before committing:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.data.acquire --validate-only --strict-counts
if ($LASTEXITCODE -ne 0) { throw "acquire validation failed" }
Test-Path "data\processed\events.parquet"
Test-Path "data\processed\category_tree.parquet"
Test-Path "data\processed\items_enriched.parquet"
uv run ruff check src/data
```

- [ ] All 4 CSVs pass `--validate-only --strict-counts`.
- [ ] All 3 Parquet files exist in `data/processed/` and pass the schema/bounds assertion check (`PARQUET_SCHEMA_BOUNDS_OK`).
- [ ] `uv run ruff check src/data` prints `All checks passed!`.

---

## Milestone 1 Git & GitHub Commit & Push (Side-by-Side Workflow)

Verify that `.gitignore` keeps raw CSVs (`data/raw/*.csv`) and Parquet outputs (`data/processed/*.parquet`) completely untracked while staging only your Python source modules, documentation, and dependency lock updates (`pyproject.toml` / `uv.lock` if modified by `uv add six`):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"

# 1. Confirm large raw and processed data files are ignored
git check-ignore -v data\raw\events.csv data\processed\events.parquet data\processed\items_enriched.parquet
if ($LASTEXITCODE -ne 0) { throw "Expected data/ files to be ignored by .gitignore" }

# 2. Inspect untracked and modified files (must NOT show data/ files or .env)
git status --short

# 3. Stage Milestone 1 deliverables (include pyproject.toml / uv.lock if updated by uv add six)
git add src\data\__init__.py src\data\acquire.py src\data\prepare.py docs\01_data_acquisition_and_schema.md pyproject.toml uv.lock
git status --short

# 4. Commit and push to origin/main
git commit -m "feat(m1): add RetailRocket acquisition and DuckDB Parquet pipeline"
git push -u origin main
git log -1 --stat
```

---

[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 00 Prerequisites & Git Setup](00_prerequisites_and_git_setup.md) | [02 Funnel & Cohort Analytics →](02_funnel_and_cohort_analytics.md)
