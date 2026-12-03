# Data and model preparation

Datasets and pretrained embeddings are not included. Obtain data you are authorized to use and keep the training, validation, and test splits separate.

## Training workbook

Place `trainingset.xlsx` in the repository root, or edit `INPUT_FILE` in `train_node_level.py`. Provide three sheets named `DL1`, `DL2`, and `DL3`. Each sheet must contain `DDC` and `description` columns.

Store every DDC code as a three-character text value, including leading zeros. The sheet identifies the classification level. For example:

| Sheet | DDC | description |
| --- | --- | --- |
| DL1 | `000` | An introductory description of computing and information. |
| DL2 | `000` | A description of general computer science topics. |
| DL3 | `005` | A description of programming and software development. |

These are illustrative synthetic descriptions, not an evaluation dataset. Supply the actual independently sampled rows for each level. Do not assume that the training script automatically creates parent-level samples from DL3 rows.

## Test workbook

The default converter expects `testset.xlsx`, sheet `DL3`, with columns `DDC` and `description`:

| DDC | description |
| --- | --- |
| `005` | A synthetic description of a book about software development. |

Run `convert_testset_for_pipelines.py` to produce the pipeline input workbook. It adds `DL1`, `DL2`, `DL3`, and `clean_description`. Training references must include the nodes and parent relationships required by the experiment.

## Embeddings

The default configuration expects `wiki-news-300d-1M-subword.vec` in the repository root. Supply this file separately or configure another supported embedding format in `embed_reference_points_v2.py`. Use matching embeddings when generating references, preparing OT distributions, and running inference. Check the model provider's license before redistributing embeddings.

## Generated files

Category features are generated under `ZSL/Category_features/DDC/`; reference matrices, metadata, and bags of words are generated under `ZSL/Reference_embeddings_v2/`. These are build artifacts and are ignored by Git. Keep their data/model provenance in your experiment records.

The `data/` directory documents the schema; it is not the default input location used by the scripts.
