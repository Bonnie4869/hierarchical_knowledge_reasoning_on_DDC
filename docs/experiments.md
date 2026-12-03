# Experiment reproduction

See the main [README](../README.md#example-workflow) for preparation and inference commands. Run those commands from the repository root. Scripts are grouped by role under `scripts/`. The preparation modules remain together for local imports and dynamic loading; pass `--training scripts/preparation` to inference commands.

## Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Install PyTorch separately for GPU runs, selecting a build compatible with the machine. Optional binary embedding formats may require `fasttext` or `gensim`. Dependencies are not pinned: the repository does not yet include a verified environment lock file.

After a successful experiment, record the environment outside the source dependency specification:

```bash
python --version
python -m pip freeze > environment-used.txt
```

## Record for each run

| Item | Record |
| --- | --- |
| Code | Git commit and pipeline filename |
| Data | Source/version, split identifiers, sampling seed and counts per DDC node |
| References | Category features, hierarchy, metadata, vector and OT-cache versions |
| Embeddings | Model name, format, dimensionality and file checksum |
| Retrieval | Top-K1, Top-K2 and semantic weights |
| Traversal | Gate setting, lookahead enabled/disabled and specialized strategy |
| OT | Regularization, ground cost, solver, term limit, iterations and tolerance |
| Hardware | CPU, RAM, GPU, device and dtype where applicable |
| Outputs | Output directory, summary files and path traces |

## Evaluation conventions

- Tune weights on validation data; use a held-out test split for final results.
- Distinguish flat weight-search results from hierarchical inference results.
- The default `--gate gold` stops traversal when the true class is outside the retained Top-K2 candidates. Use `--gate none` to continue without this gold-label stopping condition, and report the setting.
- Report Top-1 and Top-K results separately, with their evaluated sample counts. Early stopping can change which levels have predictions.
- Compare runs using matching data, embeddings, candidate limits, OT settings and hardware. State whether precomputation and model loading are included in timing.
- Use fresh output paths when rerunning commands. Keep all generated reference files from the same preparation run.

## Current validation status

The documentation examples were checked against source-level argument definitions and default paths. No end-to-end classification experiment or accuracy/runtime benchmark has been validated as part of this documentation update. External workbooks and embedding models are required for that validation.
