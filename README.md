# Hierarchical DDC Classification with Semantic Features and Optimal Transport

Research scripts for three-level Dewey Decimal Classification (DDC) using semantic reference representations, centroid retrieval, Word Mover's Distance (WMD), and Sinkhorn optimal transport (OT).

The code supports reference-feature construction, hierarchical inference, CPU/GPU experiments, precomputed OT distributions, and semantic-weight searches. This README describes the scripts in `total_code_1` only.

## Core concepts

Two independent kinds of levels are used throughout the code:

| Notation | Meaning |
| --- | --- |
| DL1 / DL2 / DL3 | DDC classification levels, represented by three-digit codes such as `100`, `130`, and `139` |
| L1 / L2 / L3 | Semantic feature layers: nouns, noun pairs, and triples |

Reference features are built independently for each DDC node, using node-specific document frequencies and TF-IDF weights. Query features use global document-frequency statistics aggregated from DL1 reference categories. Reference representations include weighted embedding centroids and bags of words for OT.

The centroid-based pipelines implement three methods:

- **`centroid`**: rank candidates using centroid similarity.
- **`centroid_wmd`**: retrieve centroid Top-K1 candidates, then rank using centroid similarity multiplied by WMD similarity.
- **`centroid_sinkhorn`**: retrieve centroid Top-K1 candidates, then rank using centroid similarity multiplied by Sinkhorn similarity.

Each level retains Top-K2 candidates. The next level searches the union of their direct children. The first ranked candidate is reported as the level's Top-1 prediction. Lookahead can incorporate child scores into node ranking.

Pure OT variants evaluate candidates without centroid retrieval or centroid/OT score fusion. Token embeddings remain at their original positions; normalized feature weights serve as OT marginals.

## Scripts

### Data and reference preparation

| Script | Purpose |
| --- | --- |
| `train_node_level.py` | Build independent category features from the DL1, DL2, and DL3 training sheets. |
| `feature_builder_node.py` | Extract semantic features with spaCy and calculate node-specific DF/TF-IDF statistics. |
| `embed_reference_points_v2.py` | Generate three reference-vector matrices, metadata, and reference bags of words. |
| `embed_reference_bows.py` | Generate reference bags of words and metadata without embedding matrices. |
| `build_pipeline_hierarchy.py` | Convert training codes into the hierarchy workbook required by the pipelines. |
| `convert_testset_for_pipelines.py` | Convert a DL3-only test workbook into pipeline input with DL1/DL2/DL3 labels and `clean_description`. |
| `sample_testset_k_per_dl3.py` | Sample exactly K records per DL3 category from a test workbook. |
| `prepare_ot_distributions.py` | Persist reference-node OT distributions for reuse. |

### Classification pipelines

| Script | Purpose |
| --- | --- |
| `pipelines.py` | CPU baseline for centroid, centroid + WMD, and centroid + Sinkhorn. |
| `pipelines_gpu.py` | Add GPU Sinkhorn computation; WMD remains CPU-based. |
| `pipelines_gpu_precomputed.py` | Add support for precomputed reference OT distributions and caching. |
| `pipelines_gpu_precomputed_six_weights.py` | Configure separate semantic-weight triplets for centroid and OT at each DDC level: six triplets in total. |
| `pipelines_gpu_precomputed_no_dl2_lookahead.py` | Experimental variant disabling DL2 lookahead. |
| `pipelines_gpu_precomputed_dl2_top3_lookahead.py` | Experimental variant using a DL2 Top-3 lookahead strategy. |
| `pipelines_gpu_pure_sinkhorn_hierarchical.py` | Pure hierarchical Sinkhorn with GPU/precomputed support. |
| `pipelines_pure_ot_hierarchical.py` | Pure hierarchical Sinkhorn/WMD; WMD runs on CPU. |

### Weight searches

| Script | Purpose |
| --- | --- |
| `search_flat_centroid_weights.py` | Search semantic weights for flat centroid Top-k retrieval at a selected DDC level. |
| `search_flat_sinkhorn_weights.py` | Search Sinkhorn weights over fixed centroid candidates. |
| `search_flat_pure_sinkhorn_weights.py` | Search pure Sinkhorn weights across all nodes at a selected DDC level. |

Flat searches evaluate a selected DDC level directly rather than following the hierarchical candidate-expansion procedure.

## Setup

Use Python 3.9 or later; the command-line code uses `argparse.BooleanOptionalAction`. The following is a starting environment based on script imports, rather than a pinned, validated dependency specification:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas openpyxl spacy POT psutil
python -m spacy download en_core_web_sm
```

GPU variants additionally require PyTorch. Install a build compatible with your CUDA environment before selecting a device such as `cuda:0`. The text `.vec` embedding path can be used without the optional loaders needed for other embedding formats; binary FastText or Word2Vec formats may require additional packages such as `fasttext` or `gensim`.

Training data, test data, pretrained word vectors, and generated reference artifacts must be supplied separately. The default embedding filename is `wiki-news-300d-1M-subword.vec`.

## Input data

### Training workbook

Place `trainingset.xlsx` in the repository root. It must contain sheets named `DL1`, `DL2`, and `DL3`, each with:

| Column | Description |
| --- | --- |
| `DDC` | A three-digit node code stored as text, preserving leading zeros, e.g. `005`. |
| `description` | Document text used to build that node's semantic features. |

The sheet determines the classification level. Code length does not determine the level. The training script uses the rows supplied in each sheet as provided.

### Test workbook

The conversion script accepts a workbook containing a `DL3` sheet with `DDC` and `description` columns. It creates pipeline-ready columns including `DL1`, `DL2`, `DL3`, and `clean_description`. For example, `139` becomes `100 → 130 → 139`, and `005` becomes `000 → 000 → 005`.

## Example workflow

Run the commands below from the repository root. They use the default training and embedding paths. To change those paths for training/reference generation, edit the configuration constants near the top of `train_node_level.py` and `embed_reference_points_v2.py`; these two scripts do not expose CLI path arguments.

### 1. Build reference artifacts

```bash
python scripts/preparation/train_node_level.py
python scripts/preparation/embed_reference_points_v2.py
python scripts/preparation/build_pipeline_hierarchy.py \
  --input trainingset.xlsx \
  --output pipeline_hierarchy.xlsx
```

Category features are written under `ZSL/Category_features/DDC/level1`, `level2`, and `level3`. Reference generation writes the following under `ZSL/Reference_embeddings_v2/`:

```text
L1_reference.npy
L2_reference.npy
L3_reference.npy
reference_metadata.pkl
reference_bows.pkl
```

### 2. Prepare the reference store and queries

```bash
python scripts/preparation/convert_testset_for_pipelines.py \
  --input testset.xlsx \
  --output testset_for_pipelines.xlsx

python scripts/pipelines/pipelines.py prepare \
  --refs ZSL/Reference_embeddings_v2 \
  --hierarchy pipeline_hierarchy.xlsx \
  --categories ZSL/Category_features/DDC \
  --store artifacts/store

python scripts/pipelines/pipelines.py queries \
  --training scripts/preparation \
  --input testset_for_pipelines.xlsx \
  --idf-categories ZSL/Category_features/DDC \
  --output artifacts/queries.jsonl
```

Here, `--training scripts/preparation` points to the directory containing the feature-builder and embedding-loader modules. The `prepare` command also accepts `--bows` as an alternative to `--categories`. Keep reference matrices, category features, metadata, and hierarchy mappings from the same data version.

### 3. Compare the CPU methods

```bash
python scripts/pipelines/pipelines.py compare \
  --store artifacts/store \
  --queries artifacts/queries.jsonl \
  --training scripts/preparation \
  --vectors wiki-news-300d-1M-subword.vec \
  --vector-format fasttext_vec \
  --topk1 4 \
  --topk2 3 \
  --weights 1 1 1 \
  --gate none \
  --output results/cpu
```

`compare` runs the three baseline methods and produces method-level path traces, summary JSON files, and `comparison.csv`. Use a fresh output location when repeating experiments; some artifacts are created with exclusive-write checks.

### 4. Optionally precompute OT distributions

```bash
python scripts/preparation/prepare_ot_distributions.py \
  --pipeline scripts/pipelines/pipelines_gpu_precomputed.py \
  --store artifacts/store \
  --training scripts/preparation \
  --vectors wiki-news-300d-1M-subword.vec \
  --vector-format fasttext_vec \
  --ot-max-terms 1000 \
  --output artifacts/reference_ot.pkl
```

For GPU inference, use `pipelines_gpu_precomputed.py` and supply `--device cuda:0`, `--precomputed-ot artifacts/reference_ot.pkl`, and the same `--ot-max-terms 1000` setting alongside the applicable pipeline arguments. Precomputation itself does not require a GPU. Check each variant's `--help` before substituting scripts.

## Experiment settings

- **`--topk1`** controls centroid candidates retained for OT refinement; **`--topk2`** controls candidates retained for hierarchical expansion. Pure OT variants ignore the legacy `--topk1` argument.
- **`--weights`** takes three relative weights for nouns, pairs, and triples. Weights are normalized internally.
- The six-weight variant exposes `--centroid-weights-dl1` through `--centroid-weights-dl3` and `--ot-weights-dl1` through `--ot-weights-dl3`, each taking three numbers.
- **`--lookahead` / `--no-lookahead`** enables or disables child-based lookahead in the baseline CLI. Specialized variants change the lookahead strategy.
- **`--gate gold`** is the default evaluation setting: traversal stops when the true label falls outside Top-K2 at a level. **`--gate none`**, used above, continues without that gold-label stopping condition. Report this setting when comparing results.
- **`--reg`**, **`--ground-cost`**, **`--max-iter`**, and **`--tolerance`** control OT computation. **`--ot-max-terms`** limits the terms retained per semantic layer.

For the complete arguments of a specific entry point, use its help command, for example:

```bash
python scripts/pipelines/pipelines.py compare --help
python scripts/pipelines/pipelines_gpu_precomputed_six_weights.py compare --help
python scripts/weight_search/search_flat_centroid_weights.py --help
```

## Reproducibility and GitHub uploads

Record the dataset split, reference-artifact version, embedding model, pipeline filename, semantic weights, Top-K settings, gate, lookahead strategy, OT settings, and device for each experiment. Search weights on a validation split and reserve a separate test split for final evaluation.

Keep large datasets, pretrained embeddings, generated stores/caches, and experiment outputs outside the source upload unless you deliberately manage them through an appropriate artifact-storage workflow. Only load trusted pickle files, since pickle deserialization can execute code.

The commands above were checked against script arguments and configuration defaults. End-to-end experiments require external data and model files; no accuracy or runtime results are claimed here.

## Repository resources

- [Dependency list](requirements.txt): core packages; optional GPU and embedding-loader dependencies are documented separately.
- [Data preparation](data/README.md): workbook schemas, synthetic examples, embedding requirements, and generated artifacts.
- [Experiment reproduction](docs/experiments.md): environment setup, run records, and evaluation conventions.

Install core dependencies with `python -m pip install -r requirements.txt`. A license has not yet been selected for this repository.

## Source layout

```text
scripts/
├── preparation/   # Data conversion, feature building, embeddings, OT preparation
├── pipelines/     # Baselines and experimental classification variants
└── weight_search/ # Flat semantic-weight searches
```

Run commands from the repository root. Training workbooks, pretrained vectors, and the generated `ZSL/` directory retain their root-level locations. `--training` identifies the preparation-module directory, not the training workbook.
