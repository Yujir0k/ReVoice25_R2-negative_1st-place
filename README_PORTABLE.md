# ReVoice Portable Run Guide

This project is now path-independent and can run on any machine (Windows/Linux/macOS) with Python and dependencies.

## 1. Prepare environment

```bash
python -m venv .venv
```

Activate venv:

- Windows (PowerShell):
```powershell
.venv\Scripts\Activate.ps1
```

- Linux/macOS:
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Install PyTorch separately if needed (recommended from official selector):

- https://pytorch.org/get-started/locally/

## 2. Input data

Put all input `.wav` files into `data/`.

## 3. Quick smoke test (first 5 files)

```bash
python final_solution_dfn2_resemble.py --input-dir data --output-dir submission_smoke --device auto --limit 5 --overwrite --zip-output submission_smoke.zip
```

## 4. Full run + submission archive

```bash
python final_solution_dfn2_resemble.py --input-dir data --output-dir submission_final_denoise --device auto --overwrite --zip-output archive.zip
```

`archive.zip` will contain only file names (flat structure), ready for submission.

## 5. CLI options

- `--device auto|cpu|cuda` (`auto` by default)
- `--limit N` process only first `N` files
- `--overwrite` reprocess existing output files
- `--zip-output archive.zip` build flat ZIP from output directory

## 6. Notes

- If CUDA path fails for `resemble-enhance` on a specific setup, script automatically falls back to CPU denoise.
- Any per-file errors are saved to `output_dir/_errors.txt`.
