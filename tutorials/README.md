# Saber tutorials

Six guided notebooks for `saberlib` **0.2.0** (imported as `saber`). Run them in order. Tutorial 06 uses the benchmark files written by Tutorial 05, with the same execution profile.

| # | Notebook | Main APIs and purpose |
| --- | --- | --- |
| 01 | [Dataset and partitions](01_dataset_and_partitions.ipynb) | `DatasetBundle`, `PartitionPlan`, `BioSievePartitionConfig`, external CSV/JSON partitions and fingerprints |
| 02 | [Classification and validation](02_classification_and_validation.ipynb) | `cross_validate()`, fold metrics, out-of-fold predictions, ROC and precision–recall analysis |
| 03 | [BioSieve-aware validation](03_biosieve_aware_validation.ipynb) | `cross_validate()` under stratified, distance-aware and MMseqs2 homology-aware partitions |
| 04 | [Hyperparameter tuning](04_hyperparameter_tuning.ipynb) | `SearchSpace`, `TuningConfig`, `tune()`, validation-only selection and protected-test evaluation |
| 05 | [Benchmarking](05_benchmarking_models_representations_and_splits.ipynb) | `BenchmarkConfig`, `benchmark()`, Roxy, Sylphy frequency and ESM2 representations |
| 06 | [Final training and persistence](06_final_training_and_model_persistence.ipynb) | `train()`, `evaluate()`, `save_model()`, `inspect_artifact()`, `load_model()` and `predict()` |

The [configuration guide](../docs/configuration.md) documents `validate_config()`, `ConfigIssue`, `saber validate-config`, and the `cross-validate` workflow name. `validate_config()` checks configuration shape; `cross_validate()` fits and evaluates models.

## Install

From a Saber clone, `uv sync --all-extras --group tutorials` installs everything the notebooks need, and `uv run pytest --nbmake tutorials/` executes them all (CI does exactly this).
The manual setup below is the alternative.

Python **3.12** is recommended and was used for Linux validation with Saber 0.2.0, BioSieve 0.2.0, Roxy 0.4.0 and Sylphy 1.2.2. Saber and Sylphy 1.2.2 support Python 3.11–3.14. From a fresh Saber clone, create an environment and install the local checkout:

```bash
python3.12 -m venv .venv  # Linux/macOS
# Windows PowerShell: py -3.12 -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e ".[biosieve]" "biosieve==0.2.0" "sylphy==1.2.2"
python -m pip install jupyterlab ipykernel pandas pyarrow matplotlib seaborn
python -m ipykernel install --user --name saber-tutorials --display-name "Saber tutorials"
jupyter lab
```

The Saber install includes NumPy, Polars, SciPy, and scikit-learn. `biosieve` is a declared Saber extra; Roxy is distributed as `roxylib` and imported as `roxy`. Notebooks 01–05 use Sylphy frequency encoding. Notebook 05 also uses Roxy descriptors and real Sylphy ESM2 embeddings; install its additional representation dependencies with `python -m pip install "roxylib==0.4.0" torch transformers`. Notebook 06 reconstructs its selected representation and needs that representation’s upstream library in the same kernel environment. Pandas/PyArrow support plotting and table conversion. Matplotlib and Seaborn draw the figures in Notebooks 02–05.

Notebook 04's Optuna branch is optional: `python -m pip install -e ".[optuna]"`. Notebook 02 can include XGBoost if its provider is installed, but the required path uses scikit-learn models. XGBoost and LightGBM are not required for this series.

For ESM2 use in Notebooks 05–06, install PyTorch and Transformers into the **same kernel environment** if Sylphy did not already install them. Choose the appropriate CPU or CUDA PyTorch command from the [official PyTorch selector](https://pytorch.org/get-started/locally/); `python -m pip install transformers` supplies the Hugging Face model loader. The ESM2 recipe uses `facebook/esm2_t6_8M_UR50D`, final-layer mean aggregation and mean token pooling. Its weights are fetched on first use from Hugging Face, so the first run needs internet access unless the checkpoint is already in a verified Hugging Face cache. Later runs use that cache. A GPU is optional; CPU inference takes longer.

The homology-aware runs in Notebooks 03 and 05 require a real `mmseqs` executable in `PATH`; verify it with `mmseqs version`. Install [MMseqs2](https://github.com/soedinglab/MMseqs2#installation) on Linux or macOS, for example with `pixi global install -c bioconda -c conda-forge mmseqs2`, or use the official static Linux build. BioSieve does not bundle MMseqs2. On Windows, run the **whole Jupyter kernel** in a Linux or WSL2 environment with MMseqs2 available there; a Windows Python kernel cannot invoke a Linux binary through its normal `PATH`. The Linux validation used the official AVX2 build and confirmed `mmseqs version` before executing the homology workflows. Notebook 06 requires Notebook 05 to complete the `Homology_MMseqs2` regime first.

## Data and execution profiles

The shared [ABP CSV](data/demo_ABP/abp_sequences.csv) contains **16,556 unique peptide sequences**, balanced as 8,278 negatives (`0`) and 8,278 antibacterial positives (`1`), with [source metadata](data/demo_ABP/metadata.json) attributed to **UniDL4BioPep** ([publication](https://academic.oup.com/bib/article/24/3/bbad135/7107929), [source repository](https://github.com/dzjxzyd/UniDL4BioPep)). The supplied metadata records an MIT license and the processing history. The CSV has `sequence,label` but no ID column. Every notebook generates `ABP_00001`, `ABP_00002`, … from the original CSV row order **before** sampling, representation generation or partitioning. The bundled CSV SHA-256 is `13c0555568efb40eed0f05a39621a8be32bf89f5b1a4a7761990de601ec60685`; notebooks check it before use. Reordering or replacing the source file changes the identity mapping and fails that check.

Notebook 01 uses all rows. Notebook 02 uses all rows for five-fold validation. Notebooks 03–06 default to an explicit **lightweight** profile: a 1,000-row reproducible stratified selection (`random_state=42`) from the full CSV, preserving the original IDs. Notebook 04 reduces random and optional Optuna searches from 20 to 5 trials. Notebook 05 uses one model seed (`42`) and 100 rather than 200 random-forest trees, for **45 requested runs**: 3 representations × 3 partitions × 1 seed × (4 models + 1 baseline). The **full** profile retains all 16,556 rows, 20 tuning trials, both seeds (`42`, `123`), 200 random-forest trees and **90 requested benchmark runs**:

```bash
# Linux/macOS
export SABER_TUTORIAL_PROFILE=full
# Windows PowerShell
$env:SABER_TUTORIAL_PROFILE = "full"
```

Set the profile before starting Jupyter. Profile-specific outputs go under `tutorials/outputs/<profile>/<notebook>/`; Notebooks 05–06 check the matching profile, source checksum and observation IDs. Outputs and caches are ignored by Git. ESM2 checkpoints use the Hugging Face cache; Sylphy's local log and cache are directed to `tutorials/outputs/.sylphy_cache/`. The full ESM2 extraction and benchmark may need substantial disk space, memory and runtime; estimate resources before running them. The notebooks can be launched from the Saber root or `tutorials/`.

## Reading the results

Saber consumes numerical features; it does not generate biological representations. Sylphy frequency encoding and Roxy descriptors operate per sequence. Scaling and imputation used for supervised fitting belong inside each training fold. Notebook 05 retains the declared Roxy feature list, rejects infinities and lets Saber's fold-local imputer handle undefined charge descriptors; it does not select features using held-out rows. The same observation IDs and targets must align across all representations. Partition fingerprints guard data identity and membership; they do not establish that a split is biologically independent.

The distance-aware split uses Euclidean distance on Sylphy frequency features. The homology-aware split uses MMseqs2 with `min_seq_id=0.50`, `coverage=0.80`, `cov_mode=0`; these settings separate the chosen clusters, not every kind of biological similarity. Different partition regimes can select different test peptides, so differences in scores can reflect both evaluation design and test composition. The common-test-observation analysis in Notebook 03 helps make this visible.

Notebook 04 chooses hyperparameters and any optimizer using validation evidence, then evaluates the protected test. Notebook 05 compares specified pipelines and records completed and failed runs. Repeated deterministic seeds are a sensitivity check, not independent biological replicates. Notebook 06 ranks eligible completed `Homology_MMseqs2` pipelines by MCC and documented tie breakers, reconstructs the chosen representation and fits on all selected labeled data. That final fit is for future inference: its training metrics are descriptive, and the benchmark score used for selection is not an independent post-selection generalization estimate. Use an independent test set or nested evaluation for that purpose.

Saber model artifacts contain a fitted model, feature schema, manifest, checksums, environment and `training_provenance.json`. Notebook 06 records the selected upstream library version there and, for ESM2, its model, layer, pooling, device and precision recipe. The artifact does **not** contain the upstream Roxy or Sylphy representation engine; transform new sequences with the recorded recipe and feature order before calling Saber. Load only trusted model artifacts.
