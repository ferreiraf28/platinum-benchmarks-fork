# Selective Human Review for Scalable Platinum Benchmark Curation

This repository is a fork of the official **Platinum Benchmarks** codebase (*Do Large Language Model Benchmarks Test Reliability?*, Vendrow et al., 2025, [`arXiv:2502.03461`](https://arxiv.org/abs/2502.03461)), developed by **Group 8 (Catarina Marques, Diana Dória, Francisco Ferreira)** for **Advanced Topics in Machine Learning (TAAC / M.IA009)** — MSc in Artificial Intelligence, University of Porto.

> [!NOTE]
> **100% Offline Execution — No LLM API Keys Required**  
> You do **not** need OpenAI, Anthropic, Google, or any other API keys to run this project. All 24-model ensemble responses are stored locally in `./cache/`, and the main deliverable ([`notebook.ipynb`](notebook.ipynb)) runs completely offline.

---

## 1. Project Overview

Vendrow et al. (2025) manually curated LLM benchmarks to remove label errors and ambiguous questions, but their triage rule flags an item for human review whenever **even 1 out of 24 models** disagrees with the original dataset label (`legacy_target`). This strict all-or-nothing rule forces extensive manual inspection even when the ensemble majority is already valid.

We propose an automated **5-signal Selective Auditor** (`M`, `V`, `Sim`, `LS`, `Hed`) calibrated at a $\le 5\%$ selective risk target on a Core Development split and evaluated zero-shot across 14 text benchmarks:

- **`S_gate` (Safety-Gated Auditor):** Used when cleaning existing benchmarks with `legacy_target` labels; defers any item where the ensemble majority disagrees with `legacy_target` so no factual benchmark answer is changed without human approval.
- **`S_comb_calib` (Blind Auditor):** Used when curating unlabeled benchmarks with no `legacy_target`, relying purely on the 5 ensemble behavior signals.

Full empirical results, visualizations, and analyses are presented in [`notebook.ipynb`](notebook.ipynb) and [`docs/report.md`](docs/report.md).

---

## 2. How to Run the Notebook

### Step 1 — Create a Python Environment & Install Dependencies
Python 3.10+ is recommended. From the repository root:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2 — Execute `notebook.ipynb`
- **Interactive (Jupyter / VS Code):**
  Open [`notebook.ipynb`](notebook.ipynb) in VS Code or run:
  ```bash
  jupyter notebook notebook.ipynb
  ```
  Select the `.venv` Python kernel and click **Run All**.
- **Headless (CLI):**
  ```bash
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 --inplace notebook.ipynb
  ```

> **Note:** On the first run, `datasets.load_dataset(...)` may download/cache benchmark question metadata from HuggingFace if not already cached locally; all 24-model LLM inference outputs are read directly from `./cache/`.

---

## 3. Repository Structure

- [`notebook.ipynb`](notebook.ipynb) — **Main deliverable:** full end-to-end narrative, tables, and visualizations (Steps 1–6).
- `src/` — Core implementation (`offline_loader.py`, `signals.py`, `auditor.py`, `evaluation.py`, `queue_analysis.py`, `cross_benchmark.py`, `inventory.py`, `utils.py`).
- `scripts/` — Data export and step validation scripts (`export_eval_table.py`, `verify_step2_signals.py`, `verify_step3_auditor.py`).
- `tests/` — Unit tests covering the core pipeline (run with `pytest`).
- `cache/` — Local 24-model LLM inference caches (no API calls needed).
- `outputs/` — Exported tables (`outputs/tables/`) and figures (`outputs/figures/`).
- `docs/` — Supporting documentation:
  - [`docs/report.md`](docs/report.md) — Empirical findings and analysis across Steps 1–6.
  - [`docs/project_proposal.md`](docs/project_proposal.md) — Research proposal and methodology.
  - [`docs/project_guide.md`](docs/project_guide.md) — Implementation playbook and checklist.
  - [`docs/pitch.md`](docs/pitch.md) — Executive summary.
  - [`docs/paper.pdf`](docs/paper.pdf) & [`docs/PracticalAssignment_TAAC.pdf`](docs/PracticalAssignment_TAAC.pdf) — Original paper and course assignment specification.
  - [`ORIGINAL_PAPER_README.md`](ORIGINAL_PAPER_README.md) — Upstream Platinum Benchmarks README.
