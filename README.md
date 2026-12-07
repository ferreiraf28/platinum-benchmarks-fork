# Selective Auditor for LLM Benchmark Curation

**Authors:** Group 8 (Catarina Marques, Diana Dória, Francisco Ferreira)  
**Course:** Advanced Topics in Machine Learning (TAAC / M.IA009), MSc in Artificial Intelligence, University of Porto  
**Repository:** [github.com/ferreiraf28/platinum-benchmarks-fork](https://github.com/ferreiraf28/platinum-benchmarks-fork) (fork of [MadryLab/platinum-benchmarks](https://github.com/MadryLab/platinum-benchmarks), Vendrow et al., 2025, [arXiv:2502.03461](https://arxiv.org/abs/2502.03461))

The full problem statement, methodology, results, and conclusions are presented in [`notebook.ipynb`](notebook.ipynb).

---

## How to Run

### 1. Create a Virtual Environment and Install Dependencies
Python 3.9+ is recommended. From the repository root:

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

### 2. Run the Notebook
- **VS Code / Jupyter:** Open [`notebook.ipynb`](notebook.ipynb), select the `.venv` Python kernel, and click **Run All** (or run `jupyter notebook notebook.ipynb`).
- **Command Line:**
  ```bash
  jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=180 --inplace notebook.ipynb
  ```

### 3. Run Unit Tests
```bash
pytest
```

---

## Offline Execution and Data Notes

- **No API keys or internet required:** `notebook.ipynb` runs offline (`HF_DATASETS_OFFLINE=1`). All ML steps (Dev/Eval split, logistic regression, 5-fold threshold calibration, queue triage, and 14-benchmark out-of-sample evaluation) run live on top of the pre-extracted feature tables in `outputs/tables/`.
- **Why feature tables are pre-extracted:** The original `./cache/*.pkl` files store raw LLM responses keyed by prompt text, without structured question/target columns. [`scripts/export_eval_table.py`](scripts/export_eval_table.py) joined `./cache/*.pkl` with `madrylab/platinum-bench-paper-version` on Hugging Face once to extract the 5 signals into `outputs/tables/`. [`outputs/tables/sample_questions.json`](outputs/tables/sample_questions.json) stores the 6 example question texts shown in the notebook so no Hugging Face download is needed.
- **Submission `.zip` vs. GitHub clone:**
  - The submission `.zip` includes both `outputs/tables/` and `./cache/`, so `notebook.ipynb` and `pytest` run immediately offline.
  - On a fresh clone from [GitHub](https://github.com/ferreiraf28/platinum-benchmarks-fork), `./cache/` (95 MB) is gitignored. Run `bash scripts/download_paper_cache.sh` first so Step 1 cache checks and `tests/test_offline_loader.py` can read `./cache/`.

---

## Repository Structure

- [`notebook.ipynb`](notebook.ipynb): Main deliverable with full analysis, tables, and plots.
- `src/`: Core modules (`offline_loader.py`, `signals.py`, `auditor.py`, `evaluation.py`, `queue_analysis.py`, `cross_benchmark.py`, `inventory.py`, `inspect_cache.py`, `utils.py`, and original upstream scripts).
- `scripts/`: Cache download, feature export, validation scripts, and upstream benchmark runners.
- `tests/`: Unit tests covering the pipeline (`pytest`).
- `cache/`: Local 24-model LLM response caches (`.pkl`, gitignored on GitHub).
- `outputs/tables/`: Pre-extracted feature tables and reference outputs used by the notebook and tests.
- `docs/`: Upstream reference files:
  - [`docs/paper.pdf`](docs/paper.pdf): Vendrow et al. (2025).
  - [`docs/outdated_original_paper_readme.md`](docs/outdated_original_paper_readme.md): Original upstream `README.md` before this fork.

**Fork Provenance:** As a fork of [MadryLab/platinum-benchmarks](https://github.com/MadryLab/platinum-benchmarks), this repository keeps original upstream files unchanged (`LICENSE`, `sources.bib`, `CHANGELOG.md`, `.env_example`, `docs/outdated_original_paper_readme.md`, `src/models.py`, `src/run_*.py`, `scripts/get_*.sh`) and adapts others for offline use (`src/utils.py`, `scripts/download_paper_cache.sh`). Every file in `src/` and `scripts/` labels its provenance (`[ORIGINAL]`, `[ORIGINAL - MODIFIED]`, or `[FORK NEW]`) at the top.
