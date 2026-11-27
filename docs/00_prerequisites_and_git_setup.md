[← Back to README](../README.md) | [Start Here](../START_HERE.md) | Next: [01 Data Acquisition & Schema →](01_data_acquisition_and_schema.md)

# Milestone 0 — Prerequisites, Environment Bootstrap & GitHub Setup

> **Milestone:** M0 (Bootstrap & Toolchain Setup)  
> **Prerequisite For:** All subsequent walkthroughs (`docs/01`–`docs/05`)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Environment:** Windows 11 Pro · Windows PowerShell `5.1.26100.9818` · Intel Core i7-10510U (4C/8T, CPU-only) · 15.8 GB RAM · Python `3.12.10` · `uv` `0.12.13`

---

**Goal:** Verify your hardware and preinstalled toolchain, master Windows PowerShell 5.1's essential rules, install and configure `Git` and GitHub CLI (`gh`), sync the `uv` virtual environment, create `.env` and empty package directories safely without UTF-8 BOMs, and push your verified Milestone 0 commit to `github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`.

---

## 0.1 Pre-Step Hardware, OS, PowerShell 5.1 & Preinstalled Toolchain Audit

Before installing anything, run this read-only inspection script in **Windows PowerShell 5.1** to confirm your exact OS, CPU/RAM headroom, execution policy, and preinstalled tools (`Python 3.12.10`, `uv 0.12.13`, `winget`).

```powershell
$PSVersionTable.PSVersion
Get-ExecutionPolicy -List
Get-Alias curl
Get-CimInstance Win32_OperatingSystem | Select-Object Caption, Version, BuildNumber
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
Get-CimInstance Win32_ComputerSystem | Select-Object @{Name="TotalRAM_GB";Expression={[math]::Round($_.TotalPhysicalMemory / 1GB, 2)}}
Get-PSDrive C | Select-Object @{Name="FreeDisk_GB";Expression={[math]::Round($_.Free / 1GB, 2)}}
python --version
uv --version
winget --version
```

**Expected Baseline Output:**
- `PSVersion`: `5.1.26100.9818` (`Desktop` edition; `pwsh` / PowerShell 7 is not installed)
- `Get-ExecutionPolicy -List`: All scopes `Undefined` (effective policy is `Restricted`)
- `Get-Alias curl`: `curl -> Invoke-WebRequest`
- `Caption`: `Microsoft Windows 11 Pro` (`Version 10.0.26200`, `BuildNumber 26200`)
- `Processor`: `Intel(R) Core(TM) i7-10510U CPU @ 1.80GHz`, `4` cores, `8` logical processors
- `TotalRAM_GB`: `15.79` (`15.8 GB` total; close heavy apps if free RAM drops below ~3 GB before M1/M3)
- `python`: `Python 3.12.10`
- `uv`: `uv 0.12.13`
- `winget`: `v1.29.380` (or newer)

*(Note: `psql` and Docker are not preinstalled on this machine. All SQL analytics in Milestone 1 and Milestone 2 run in-process via `duckdb`, so no external database server is needed.)*

---

## 0.2 Windows PowerShell 5.1 Essential Rules

Every command in this repository is written and parser-checked for **Windows PowerShell 5.1**. Keep these four rules in mind to avoid silent errors:

1. **Never use `&&` to chain commands:** PowerShell 5.1 fails immediately with `The token '&&' is not a valid statement separator in this version.` Place commands on separate lines, separate them with `;`, or guard with `if ($LASTEXITCODE -eq 0) { <next command> }`.
2. **Never pass GNU flags to `curl`:** In PowerShell 5.1, `curl` is an alias for `Invoke-WebRequest`. Always call **`curl.exe`** or `Invoke-WebRequest -UseBasicParsing` when downloading files.
3. **`Restricted` ExecutionPolicy blocks `.ps1` activation scripts:** Running `.\.venv\Scripts\Activate.ps1` raises `PSSecurityException`. Always run Python tools through **`uv run`** (`uv run python`, `uv run ruff`, `uv run pytest`), which executes `.venv\Scripts\python.exe` directly with zero `.ps1` script execution. If you still want manual shell activation later, you may optionally run:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

4. **Always write UTF-8 without BOM using `(Join-Path $PWD "<relative_path>")`:** PowerShell 5.1's built-in UTF-8 cmdlets (`Set-Content` / `Out-File` with UTF-8) inject a 3-byte `EF BB BF` Byte Order Mark that breaks `.gitignore` line 1 and strict parsers. In addition, `.NET`'s `[System.IO.File]::WriteAllText` resolves bare relative paths against `[System.Environment]::CurrentDirectory`, which does **not** update when you run `Set-Location`. Always combine `(Join-Path $PWD "<file>")` with `[System.Text.UTF8Encoding]::new($false)`.

---

## 0.3 Refresh `PATH`, Install `Git` & `GitHub CLI` (`winget`), and Verify

Even when `winget` has already installed `Git` (such as `Git.MinGit` under `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Git.MinGit_<id>\cmd`) or `GitHub CLI` (`C:\Program Files\GitHub CLI\`), an already-open VS Code or IDE terminal can hold a stale `$env:Path` that does not yet reflect the Windows Registry. Refreshing `$env:Path` from the Registry **first** prevents redundant installs, and guarded `winget install` ensures any missing tool is installed cleanly.

Run this block in PowerShell 5.1:

```powershell
# 1. Refresh PATH from Windows Registry (Machine + User) in the current session
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

# 2. Install Git and GitHub CLI only if missing from PATH
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    winget install --id Git.Git -e --source winget
} else {
    Write-Host "git is already available: $((Get-Command git).Source)"
}

if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
    winget install --id GitHub.cli -e --source winget
} else {
    Write-Host "gh is already available: $((Get-Command gh).Source)"
}

# 3. Refresh PATH again so newly installed tools work without restarting the shell
$env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")

# 4. Verify installed versions and paths
Get-Command git, gh | Format-Table Name, Source -AutoSize
git --version
gh --version
```

**Expected Verification Check:**
- `git --version` outputs `git version 2.56.1.windows.1` (or newer). Note: if `Git.MinGit` was previously installed via `winget`, `git.exe` and `git-credential-manager.exe` work identically for all Git and HTTPS operations; if you ever want full Git Bash or GUI tools, run `winget install --id Git.Git -e --source winget`.
- `gh --version` outputs `gh version 2.105.0` (or newer).

> **Optional Note for Stage 1 ALS (`implicit`) in Milestone 3:**  
> This project's `pyproject.toml` isolates `implicit==0.7.3` inside `[project.optional-dependencies] als` because `C:\Windows\System32\vcomp140.dll` (Microsoft Visual C++ 2015–2022 OpenMP runtime) is not installed by default on this machine. Primary Stage 1 candidate generation uses pure `scipy.sparse` time-decayed co-visitation + `sklearn.decomposition.TruncatedSVD`, which needs zero extra DLLs. If you ever choose to install the optional `als` extra later, install the VC++ Redistributable first:

```powershell
winget install --id Microsoft.VCRedist.2015+.x64 -e --source winget
```

---

## 0.4 Configure Git Identity & Authenticate GitHub CLI

Configure your global Git author identity and default `main` branch (`~/.gitconfig`), then authenticate GitHub CLI (`gh`) for `github.com/kabeerkabeerkabeer`.

```powershell
git config --global user.name "Kabeer Ali"
git config --global user.email "kabeerali04@outlook.com"
git config --global init.defaultBranch main
git config --global --list
```

Now authenticate `gh` via your browser:

```powershell
gh auth login
```

When prompted interactively by `gh auth login`, select:
1. Where do you use GitHub? -> **GitHub.com**
2. What is your preferred protocol for Git operations on this host? -> **HTTPS**
3. Authenticate Git with your GitHub credentials? -> **Yes**
4. How would you like to authenticate GitHub CLI? -> **Login with a web browser** (copy the one-time code and authorize in your browser)

**Verification Check:**
```powershell
gh auth status
```
Expected output: `Logged in to github.com account KabeerKabeerKabeer` with `Git operations protocol: https` and valid token scopes (`repo`, `read:org`, `gist`).

*(Fallback if you prefer not to use `gh` auth: Git for Windows / MinGit includes Git Credential Manager (`credential.helper=manager` in system config). On your first `git push -u origin main`, GCM opens a GitHub browser OAuth prompt or accepts a Fine-Grained Personal Access Token with `Contents: Read and write`.)*

---

## 0.5 Sync Virtual Environment (`uv sync --group dev`) & Verify All Imports

Navigate to the project root and install all 13 core dependencies (`duckdb`, `pandas`, `numpy`, `scipy`, `pyarrow`, `scikit-learn`, `lightgbm`, `mlflow`, `matplotlib`, `seaborn`, `kaggle`, `six`, `python-dotenv`) plus `dev` tools (`pytest`, `ruff`).

> **Why `six>=1.16.0` is included in `pyproject.toml`:** `kaggle>=1.6.0` resolves to `kaggle==2.2.5`, whose package metadata omits `six` even though `kaggle/models/upload_file.py` runs `import six` at runtime. Including `"six>=1.16.0"` ensures `uv run kaggle --version` and `import kaggle` succeed cleanly. Also note `pyproject.toml` omits `[build-system]` intentionally so `uv sync --group dev` succeeds before `src/` exists.

```powershell
Set-Location "$HOME\Desktop\ECommerce-Recommender-Audit"
uv sync --group dev
uv run python --version
uv run ruff --version
uv run ruff check .
uv run pytest --version
uv run kaggle --version
```

Next, verify all 12 core package imports in one command:

```powershell
uv run python -c "import duckdb, pandas, numpy, scipy, pyarrow, sklearn, lightgbm, mlflow, matplotlib, seaborn, kaggle, dotenv; print('ALL_12_IMPORTS_OK')"
```

**Expected Verification Check:**
- `uv sync --group dev` creates `.venv\` and exits `0` without installing optional `implicit`.
- `uv run ruff check .` prints `All checks passed!`.
- `uv run pytest --version` prints `pytest 9.2.0` (or `>=8.0.0`). Note: **do not run bare `uv run pytest` yet in Milestone 0**—until `tests/test_*.py` is created in Milestone 3/5, `pytest` exits with code `5` (`No files were found in testpaths`).
- `uv run kaggle --version` prints `Kaggle CLI 2.2.5` (or newer).
- `uv run python -c "<import check>"` prints `ALL_12_IMPORTS_OK` (you may also see a harmless `INFO mlflow.agent.hint` line and Kaggle unauthenticated notice until Milestone 1 credentials are added; both exit `0`).

---

## 0.6 Create `.env` Safely From `.env.example`

Copy `.env.example` to `.env` using a guard so an existing customized `.env` is never overwritten.

```powershell
Set-Location "$HOME\Desktop\ECommerce-Recommender-Audit"
$envTarget = Join-Path $PWD ".env"
if (-not (Test-Path $envTarget)) {
    Copy-Item -Path (Join-Path $PWD ".env.example") -Destination $envTarget
    Write-Host "Created .env from .env.example"
} else {
    Write-Host ".env already exists; skipping copy to preserve existing values."
}
Get-Content $envTarget
```

**Expected Verification Check:**
- `.env` exists and displays the 7 configuration keys (`MLFLOW_TRACKING_URI=sqlite:///mlflow.db`, `MLFLOW_EXPERIMENT_NAME=retailrocket_two_stage_recommender`, `RETAILROCKET_DATA_DIR=data/raw`, `PROCESSED_DATA_DIR=data/processed`, `REPORTS_DIR=reports`, `RANDOM_SEED=42`, `N_THREADS=4`).

---

## 0.7 Create Package Directories & UTF-8 No-BOM Markers

Create the project directories (`src/`, `sql/`, `tests/`, `data/`, `models/`, `reports/figures/`) and write empty UTF-8 no-BOM `__init__.py` and `.gitkeep` markers. Remember to always wrap relative paths with `(Join-Path $PWD "<relative_path>")` when calling `[System.IO.File]::WriteAllText`.

*(Git ignores empty directories, so `sql\.gitkeep` and `reports\figures\.gitkeep` keep tracked empty directories visible in Milestone 0, while gitignored `data\raw`, `data\processed`, and `models` stay local-only.)*

```powershell
Set-Location "$HOME\Desktop\ECommerce-Recommender-Audit"

$dirs = @(
    "src",
    "src\data",
    "src\analytics",
    "src\recommender",
    "src\audit",
    "sql",
    "tests",
    "data\raw",
    "data\processed",
    "models",
    "reports\figures"
)

foreach ($d in $dirs) {
    New-Item -ItemType Directory -Path (Join-Path $PWD $d) -Force | Out-Null
}

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$markers = @(
    "src\__init__.py",
    "src\data\__init__.py",
    "src\analytics\__init__.py",
    "src\recommender\__init__.py",
    "src\audit\__init__.py",
    "tests\__init__.py",
    "sql\.gitkeep",
    "reports\figures\.gitkeep"
)

foreach ($m in $markers) {
    $fullPath = Join-Path $PWD $m
    if (-not (Test-Path $fullPath)) {
        [System.IO.File]::WriteAllText($fullPath, "", $utf8NoBom)
    }
}

# Verification: list created directories/files and confirm zero BOM on scaffold files
Get-ChildItem -Recurse -Depth 2 -Name
$bomCheck = @("pyproject.toml", ".gitignore", ".env.example", "src\__init__.py")
foreach ($f in $bomCheck) {
    $bytes = [System.IO.File]::ReadAllBytes((Join-Path $PWD $f))
    $hasBom = ($bytes.Length -ge 3 -and $bytes[0] -eq 0xEF -and $bytes[1] -eq 0xBB -and $bytes[2] -eq 0xBF)
    Write-Host ("{0}: BOM={1}" -f $f, $hasBom)
}
```

**Expected Verification Check:**
- All 11 directories and 8 marker files appear in `Get-ChildItem`.
- Every checked file prints `BOM=False`.

---

## 0.8 Side-by-Side Git Initialization, `.gitignore` Audit & Milestone 0 Push

Initialize the local Git repository on branch `main`, verify that `.gitignore` blocks secrets, virtual environments, raw data, and model binaries **while allowing** `.env.example`, `reports/*.csv`, `reports/*.json`, and `reports/figures/*.png`, and push Milestone 0 to GitHub.

### Step 1 — Initialize Git & Verify `.gitignore` Rules

```powershell
Set-Location "$HOME\Desktop\ECommerce-Recommender-Audit"
git init -b main

# Verify gitignored paths (prints matching .gitignore rule for EVERY path below and exits 0)
git check-ignore -v .env .venv data\raw\events.csv foo.csv data\processed\events.parquet mlflow.db mlruns\0\run mlartifacts\1 models\lgbm.pkl models\lgbm.lgb models\lgbm.joblib models\lgbm.txt __pycache__ .pytest_cache .ruff_cache

# Verify tracked paths are NOT ignored (without -v, prints ZERO output and exits 1;
# with -v, prints the '!' negation rules such as !.env.example and !reports/*.csv)
git check-ignore .env.example reports\funnel_summary.csv reports\recommender_metrics.json reports\figures\audit_1_popularity_vs_discovery.png
Write-Host ("TRACKED_CHECK_EXIT=" + $LASTEXITCODE)
git check-ignore -v .env.example reports\funnel_summary.csv reports\recommender_metrics.json reports\figures\audit_1_popularity_vs_discovery.png
```

**Expected Verification Check:**
- The first `git check-ignore -v` command prints matching `.gitignore` ignore lines for all 15 ignored paths (for example `.gitignore:29:.env`, `.gitignore:24:.venv/`, `.gitignore:44:data/`, `.gitignore:45:*.csv`).
- `git check-ignore` (without `-v`) produces **no output** and prints `TRACKED_CHECK_EXIT=1`, while `git check-ignore -v` prints the `!` negation lines (`!.env.example`, `!reports/*.csv`, `!reports/*.json`, `!reports/figures/*.png`), proving those report artifacts and `.env.example` stay tracked.

### Step 2 — Inspect `git status`, Commit & Create Public GitHub Repository

```powershell
Set-Location "$HOME\Desktop\ECommerce-Recommender-Audit"
git status
git add .
git status
git commit -m "chore(m0): initialize repository scaffold and uv environment"
gh repo create ecommerce-recommender-audit --public --source=. --remote=origin --push
git log -1 --stat
```

*(Confirm `git status` after `git add .` does NOT list `.env`, `.venv/`, `data/`, or `models/`. Only `README.md`, `START_HERE.md`, `pyproject.toml`, `.gitignore`, `.env.example`, `uv.lock`, `docs/*.md`, `src/**/__init__.py`, `tests/__init__.py`, `sql/.gitkeep`, and `reports/figures/.gitkeep` should be staged.)*

*(Fallback if you created the empty repository manually on `https://github.com/kabeerkabeerkabeer` in the browser instead of using `gh repo create`:)*

```powershell
git remote add origin https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit.git
git branch -M main
git push -u origin main
git log -1 --stat
```

---

## 0.9 Milestone 0 Definition of Done Gate

Run this final Milestone 0 gate check before proceeding to Milestone 1:

```powershell
Set-Location "$HOME\Desktop\ECommerce-Recommender-Audit"
git --version
gh auth status
uv run ruff check .
uv run kaggle --version
uv run python -c "import duckdb, pandas, numpy, scipy, pyarrow, sklearn, lightgbm, mlflow, matplotlib, seaborn, kaggle, dotenv; print('ALL_12_IMPORTS_OK')"
git status
git log -1 --oneline
```

**Gate Criteria (all must pass):**
- [ ] `git --version` and `gh auth status` succeed and show `KabeerKabeerKabeer`
- [ ] `uv run ruff check .` passes with `All checks passed!`
- [ ] `uv run kaggle --version` exits `0`
- [ ] `ALL_12_IMPORTS_OK` prints with exit code `0`
- [ ] `.env` exists locally and is NOT tracked by `git status`
- [ ] `git log -1 --oneline` shows `chore(m0): initialize repository scaffold and uv environment` pushed to `origin/main`

---

[← Back to README](../README.md) | [Start Here](../START_HERE.md) | Next: [01 Data Acquisition & Schema →](01_data_acquisition_and_schema.md)
