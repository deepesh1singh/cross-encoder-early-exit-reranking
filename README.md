# Efficient Re-ranking with Cross-encoders via Early Exit

This repository contains the experimental code for the paper **“Efficient Re-ranking with Cross-encoders via Early Exit.”** It is intended to reproduce and evaluate the experiments described in the paper, including similarity-based early-exit strategies, inference-time performance measurements, comparisons with early-exit MonoBERT implementations, and evaluation across in-domain and out-of-domain information-retrieval datasets.

The implementation builds on PyTorch, Hugging Face Transformers, and `ir_datasets`. It also includes an adapted copy of the early-exiting MonoBERT (`eemb`) implementation. See [`src/eemb/README.md`](src/eemb/README.md) for the changes made to that code.

> **Scope:** This repository is an experimental research implementation. The supplied scripts are designed to run the paper's experiments; they are not packaged as a general-purpose reranking service or command-line prediction API.

---

## Table of contents

- [Project overview](#project-overview)
- [How the approach works](#how-the-approach-works)
- [Repository structure](#repository-structure)
- [Requirements](#requirements)
- [Environment setup](#environment-setup)
- [Data and storage layout](#data-and-storage-layout)
- [Running the experiments](#running-the-experiments)
  - [RQ1: Similarity measures](#rq1-similarity-measures)
  - [RQ2: Early-exit strategies](#rq2-early-exit-strategies)
  - [RQ3: In-domain performance comparison](#rq3-in-domain-performance-comparison)
  - [BM25 candidate runs](#bm25-candidate-runs)
  - [RQ4: Out-of-domain evaluation and list truncation](#rq4-out-of-domain-evaluation-and-list-truncation)
  - [RQ5: Comparison across reranker models](#rq5-comparison-across-reranker-models)
- [Important command-line options](#important-command-line-options)
- [Evaluation metrics](#evaluation-metrics)
- [Outputs](#outputs)
- [Reproducibility notes and troubleshooting](#reproducibility-notes-and-troubleshooting)
- [Acknowledgements and related implementation](#acknowledgements-and-related-implementation)
- [License](#license)

---

## Project overview

Cross-encoders are commonly used to rerank candidate documents retrieved for a query. A cross-encoder jointly processes the query and a candidate document and produces a relevance score. This can provide strong ranking quality, but scoring a large candidate set requires running the transformer model for many query-document pairs.

This project investigates **early exit (EE)** as a way to reduce the computation used during cross-encoder reranking. Instead of requiring every candidate to go through the complete model, the experiments study signals derived from intermediate representations and exit decisions. The repository evaluates the resulting quality and computational cost under several settings.

The experiment scripts cover:

1. Comparing similarity measures used by the early-exit approach.
2. Simulating different early-exit strategies and parameters.
3. Measuring inference time and ranking effectiveness against baseline and early-exit systems.
4. Evaluating out-of-domain datasets and the effect of candidate-list truncation.
5. Comparing different cross-encoder model families.

The repository includes experiment scripts and supporting model code rather than a pre-trained model checkpoint or a ready-to-run application.

## How the approach works

At a high level, the reranking workflow is:

1. **Candidate retrieval:** A first-stage retrieval run supplies candidate documents for each query. The repository uses existing scored-document runs or creates BM25 runs for BEIR datasets.
2. **Query-document encoding:** A cross-encoder tokenizes a query together with a candidate document and processes the pair with a transformer.
3. **Intermediate-layer signals:** The implementation can inspect intermediate model representations and calculate similarity-based signals. RQ1 evaluates the similarity variants `amax`, `max`, `mean`, and `mean_centroid`.
4. **Early-exit decision:** The configured exit strategy and its parameters determine which candidates can stop early and which continue through additional computation.
5. **Evaluation:** The experiments compare ranking effectiveness and runtime-related measurements with the corresponding baseline systems.

The repository also contains code for evaluating the early-exiting MonoBERT implementation (`eemb`) and a sliced-model implementation in `src/mini_berts.py`.

This is a high-level description of the experimental pipeline. The exact exit logic, similarity calculations, and evaluation procedures are implemented in the Python source files under `src/`.

---

## Repository structure

```text
cross-encoder-early-exit-reranking/
│
├── Dockerfile
├── LICENSE
├── README.md
│
├── rq1.sh
├── rq2.sh
├── rq3.sh
├── rq3_run_all.sh
├── rq4.sh
├── rq4_run_all.sh
├── rq5.sh
├── rq5_run_all.sh
│
├── replicate-paper.ipynb
│
└── src/
    ├── 00_rq1_compute.py
    ├── 00_rq1_eval.py
    ├── 00_rq1_prepoc_train_subset.py
    ├── 01_rq2.py
    ├── 02_speed_test_full.py
    ├── 02_speed_test_see.py
    ├── 02_speed_test_eemb.py
    ├── 03_bm25_beir_runs.py
    ├── compute_distances.py
    ├── mini_berts.py
    ├── utils.py
    │
    ├── asnq_dataset/
    ├── eemb/
    └── ft_monox/
```

### Main files

| File | Purpose |
|---|---|
| `rq1.sh` | Runs the RQ1 preprocessing, score computation, and similarity evaluation workflow. |
| `rq2.sh` | Runs the RQ2 early-exit strategy simulation. |
| `rq3.sh` | Runs the full-model, SEE, and eeMB/eeMB+ speed tests for one dataset and configuration. |
| `rq3_run_all.sh` | Runs the configured RQ3 in-domain experiments. |
| `rq4.sh` | Runs the RQ4 comparison for one dataset and candidate-list truncation value. |
| `rq4_run_all.sh` | Runs RQ4 over the configured BEIR datasets and truncation levels. |
| `rq5.sh` | Compares full-model and SEE evaluation for the configured models on one dataset. |
| `rq5_run_all.sh` | Runs RQ5 over the configured BEIR datasets. |
| `src/00_rq1_compute.py` | Computes model scores and intermediate outputs for the RQ1 training-set sample. |
| `src/00_rq1_eval.py` | Evaluates the similarity results produced for RQ1. |
| `src/00_rq1_prepoc_train_subset.py` | Prepares the training-set sample used by RQ1. |
| `src/01_rq2.py` | Simulates and evaluates early-exit strategies using previously computed results. |
| `src/02_speed_test_full.py` | Measures the full-model inference baseline. |
| `src/02_speed_test_see.py` | Measures inference with the SEE early-exit configuration. |
| `src/02_speed_test_eemb.py` | Measures the early-exiting MonoBERT implementation and its batched variant. |
| `src/03_bm25_beir_runs.py` | Generates BM25 candidate runs for BEIR datasets. |
| `src/compute_distances.py` | Computes token-representation similarity/distance information from model hidden states. |
| `src/mini_berts.py` | Implements sliced transformer components used by the experimental inference code. |
| `src/utils.py` | Shared batching, dataset, evaluation, and early-exit utilities. |
| `src/eemb/` | Adapted early-exiting MonoBERT implementation. |
| `src/ft_monox/` | Mono-X training and dataset preprocessing utilities. |
| `src/asnq_dataset/` | ASNQ dataset integration and preprocessing. |
| `replicate-paper.ipynb` | Notebook containing experiment headings and replication-related material. |

---

## Requirements

The provided Docker environment is based on NVIDIA's PyTorch 23.03 container and installs the following packages and system dependencies:

- Python (provided by the NVIDIA PyTorch container)
- PyTorch (provided by the base container)
- CUDA-compatible NVIDIA GPU runtime
- Hugging Face `transformers`
- Hugging Face `datasets`
- `ir_datasets`
- `ir_measures`
- Java Development Kit (JDK)
- SWIG

The scripts also import common Python packages including NumPy, pandas, and tqdm. These may be available through the base image or its dependencies.

**Hardware:** The experiment scripts are configured with CUDA devices in the supplied shell scripts. A compatible NVIDIA GPU and NVIDIA Container Toolkit are therefore expected for the documented Docker workflow. Runtime and storage requirements depend on the selected datasets, models, batch sizes, and number of repetitions.

There is no standalone `requirements.txt` in the supplied repository. The Dockerfile is the repository's documented environment definition.

---

## Environment setup

### 1. Clone or extract the repository

```bash
git clone <repository-url>
cd cross-encoder-early-exit-reranking
```

If you downloaded the source as a ZIP file, extract it and open a terminal in the extracted project directory.

### 2. Prepare the host directories

The Docker setup expects directories for datasets, Hugging Face cache, PyTorch cache, and experiment data. Create the data directory used by the container:

```bash
mkdir -p ../see-data
mkdir -p ~/.ir_datasets
mkdir -p ~/.cache/huggingface
mkdir -p ~/.cache/torch
```

The `../see-data` directory is mounted into the container at `/data`.

### 3. Build the Docker image

Run this command from the repository root:

```bash
docker build \
  --build-arg UID=$(id -u) \
  --build-arg UNAME=$(id -un) \
  -t see:v0.1 \
  - < Dockerfile
```

The Dockerfile uses `nvcr.io/nvidia/pytorch:23.03-py3`, installs the additional packages and system dependencies, sets `/code` as the working directory, and creates a container user matching the host user's UID and username.

### 4. Start the container

The following command follows the volume layout documented by the original project:

```bash
docker run --runtime nvidia \
  --user $(id -un) \
  --gpus '"device=0"' \
  --name see \
  --rm \
  -i \
  -v .:/code/ \
  -v ~/.ir_datasets:/ir_datasets/ \
  -v ~/.cache/huggingface:/hf/ \
  -v ~/.cache/torch:/home/$(id -un)/.cache/torch \
  -v ../see-data:/data \
  --shm-size 100G \
  -t see:v0.1 bash
```

This opens a shell inside the container. Run the experiment commands from `/code`, which is the mounted repository directory.

### 5. Understand the mounted directories

| Host path | Container path | Purpose |
|---|---|---|
| Current repository directory | `/code` | Source code and experiment scripts. |
| `~/.ir_datasets` | `/ir_datasets` | `ir_datasets` dataset cache. |
| `~/.cache/huggingface` | `/hf` | Hugging Face model and tokenizer cache. |
| `~/.cache/torch` | `/home/<username>/.cache/torch` | PyTorch cache. |
| `../see-data` | `/data` | Experiment inputs, model checkpoints, and generated outputs. |

The Dockerfile sets `IR_DATASETS_HOME=/ir_datasets` and `TRANSFORMERS_CACHE=/hf`.

> **Important:** The shell scripts use absolute paths under `/data`, including `/data/models/eemb/` and `/data/rq*`. Prepare the required model directories and data before running the corresponding experiments. The repository ZIP does not include those external datasets or model checkpoints.

---

## Data and storage layout

The experiment scripts expect data and model files outside the source repository. The documented container layout uses `/data` for these files.

A typical layout based on the paths referenced by the scripts is:

```text
/data/
├── models/
│   └── eemb/
│       ├── asnq/
│       └── msmarco/
│
├── rq1/
├── rq2/
├── rq3/
├── rq4/
├── rq5/
└── beir-bm25-runs/
```

The exact contents of the model directories must match the model files expected by the relevant scripts. In particular, the RQ3 and RQ4 scripts refer to the eeMB model directories, while the RQ1 scripts download/load the model identifiers passed to Hugging Face Transformers.

Datasets are accessed through `ir_datasets`. Depending on the experiment, the scripts use MS MARCO passage, TREC Deep Learning, ASNQ, and BEIR datasets. Dataset availability and identifiers must be supported by the installed `ir_datasets` version.

---

## Running the experiments

Run these commands **inside the Docker container**, from the repository root (`/code`).

The shell scripts use CUDA settings and predefined paths. Review the relevant script before execution if your GPU index, model locations, output directory, batch size, or dataset setup differs from the defaults.

### RQ1: Similarity measures

RQ1 prepares a sample of 100 documents from the judged MS MARCO passage training set, computes model outputs, and evaluates different similarity measures.

Run:

```bash
./rq1.sh /data/rq1 128
```

Arguments:

| Argument | Description |
|---|---|
| `/data/rq1` | Output/data directory passed to the RQ1 script. |
| `128` | Batch size used for model scoring. Adjust it to fit available GPU memory. |

The script performs these steps:

1. Runs `src/00_rq1_prepoc_train_subset.py` to prepare the sample.
2. Computes scores using the configured models:
   - `veneres/monobert`
   - `veneres/monoelectra`
   - `cross-encoder/ms-marco-MiniLM-L-12-v2`
3. Uses exit level `13` for the score-computation calls.
4. Evaluates the following similarity variants:
   - `amax`
   - `max`
   - `mean`
   - `mean_centroid`

The script includes a comment noting that the paper reports results for `veneres/monobert`; the other configured models are included for completeness.

The evaluation output is written under the supplied RQ1 data directory.

### RQ2: Early-exit strategies

RQ2 reuses results computed for RQ1 to simulate different early-exit settings and evaluate their effects.

Run:

```bash
./rq2.sh
```

This invokes:

```bash
python src/01_rq2.py
```

The script's optional arguments, including its data and output directory settings, are defined in `src/01_rq2.py`. Inspect that file before running if your data is stored somewhere other than its configured defaults.

The default output directory in the Python script is `/data/rq2`.

### RQ3: In-domain performance comparison

RQ3 compares the full cross-encoder with SEE and eeMB-based configurations. The single-dataset runner is `rq3.sh`; the supplied batch runner executes the configured in-domain experiments.

Run all configured RQ3 experiments:

```bash
./rq3_run_all.sh
```

The batch script runs these configurations:

| Dataset | Model | Evaluation metric |
|---|---|---|
| ASNQ (`asnq`) | `veneres/monobert-asnq` | nDCG |
| MS MARCO passage dev | `veneres/monobert-msmarco` | RR |
| TREC DL 2019 judged | `veneres/monobert-msmarco` | nDCG |

The runner uses batch size `128`, device `cuda:0`, and the eeMB model directories under `/data/models/eemb/`.

For each dataset, `rq3.sh` runs:

- A full-model speed test.
- SEE speed tests with `exit_param` values `0.2`, `0.3`, `0.4`, `0.5`, and `0.9`.
- eeMB+ tests with `nc` values `0.7`, `0.8`, `0.9`, `0.95`, and `1`.
- Original eeMB tests with batch size `1` and the same `nc` values.

To run one custom configuration, use:

```bash
./rq3.sh <batch_size> <device> <model> <eemb_model_path> <output_directory> <dataset_name> <n_reps> <evaluation_metric>
```

For example, the structure of one invocation is:

```bash
./rq3.sh 128 cuda:0 veneres/monobert-msmarco \
  /data/models/eemb/msmarco/ \
  /data/rq3/ \
  msmarco-passage/dev \
  1 rr
```

### BM25 candidate runs

RQ4 and RQ5 use candidate-document runs stored under `/data/beir-bm25-runs` by default. Generate the BEIR BM25 runs with:

```bash
python src/03_bm25_beir_runs.py
```

The script's default output directory is:

```text
/data/beir-bm25-runs
```

To select another output directory:

```bash
python src/03_bm25_beir_runs.py --save_dir /path/to/beir-bm25-runs
```

The speed-test utilities load candidate runs from the configured score-document directory. Make sure the generated filenames and dataset identifiers match the paths expected by the evaluation scripts.

### RQ4: Out-of-domain evaluation and list truncation

RQ4 evaluates the configured MonoBERT baseline and early-exit settings on BEIR datasets. It also varies the number of candidates retained in the input ranking list.

Run all configured RQ4 experiments:

```bash
./rq4_run_all.sh
```

The script evaluates candidate-list truncation values:

```text
100, 500, 1000
```

For each truncation value, it runs the configured BEIR dataset collection, including ArguAna, Climate-FEVER, CQADupStack subsets, DBPedia-Entity, FEVER, FiQA, HotpotQA, MS MARCO, NFCorpus, Natural Questions, Quora, SCIDOCS, SciFact, TREC-COVID, and Webis-Touche2020.

The single-dataset runner has this argument order:

```bash
./rq4.sh <batch_size> <device> <eemb_model_path> <output_directory> <dataset_name> <n_reps> <list_truncation>
```

Example:

```bash
./rq4.sh 128 cuda:0 /data/models/eemb/msmarco/ \
  /data/rq4/ beir/arguana 1 1000
```

The script uses the following fixed settings:

- SEE `exit_param`: `0.3`
- eeMB `nc`: `0.95`
- Evaluation metric: nDCG
- Baseline model: `veneres/monobert`

### RQ5: Comparison across reranker models

RQ5 compares full-model inference with SEE for multiple cross-encoder models on the configured BEIR datasets.

Run all configured RQ5 experiments:

```bash
./rq5_run_all.sh
```

The models configured in `rq5.sh` are:

- `veneres/monoelectra`
- `cross-encoder/ms-marco-MiniLM-L-12-v2`
- `naver/trecdl22-crossencoder-electra`

The script uses a candidate-list truncation value of `1000`, SEE `exit_param` of `0.3`, and nDCG evaluation.

To run one dataset manually:

```bash
./rq5.sh <batch_size> <device> <output_directory> <dataset_name> <n_reps>
```

Example:

```bash
./rq5.sh 128 cuda:0 /data/rq5/ beir/arguana 1
```

---

## Important command-line options

The Python runners expose additional options. The following are the main options defined in the shared speed-test utilities and scripts.

| Option | Meaning |
|---|---|
| `--device` | PyTorch device, for example `cuda`, `cuda:0`, or `cpu` where supported. |
| `--dataset` | `ir_datasets` dataset identifier used by the experiment. |
| `--batch_size` | Number of query-document pairs processed together where batching is supported. |
| `--n_reps` | Number of repetitions used by speed-test scripts. |
| `--eval_metric` | Evaluation metric selector. The shared utility defines `ndcg` and `rr`. |
| `--list_truncation` | Limits the candidate list to the specified number of documents. |
| `--scoreddoc_path` | Directory containing candidate scored-document runs; defaults to `/data/beir-bm25-runs` in the shared utility. |
| `--exit_level` | Exit-layer setting used by early-exit evaluation. |
| `--exit_mode` | Selects the early-exit strategy. |
| `--exit_param` | Parameter controlling the selected early-exit strategy. |
| `--exit_k` | Top-k parameter used by relevant early-exit strategies. |
| `--exit_sim` | Similarity signal used by the SEE speed-test script. |

For the complete list of arguments and their defaults, run a script with `--help`, for example:

```bash
python src/02_speed_test_see.py --help
python src/02_speed_test_full.py --help
python src/02_speed_test_eemb.py --help
python src/01_rq2.py --help
```

---

## Evaluation metrics

The shared utility code defines these evaluation metric choices:

- **nDCG@10 (`ndcg`):** normalized discounted cumulative gain at rank 10.
- **RR@10 (`rr`):** reciprocal rank at rank 10.

The experiment scripts select the metric appropriate to each experiment. Do not assume that every RQ uses the same metric; refer to the corresponding runner and command arguments.

The speed-test scripts also report runtime-related measurements. The shared utility includes reporting for total elapsed time, time per scored document, and query-time measurements. Consult the generated CSV files and the relevant experiment script for the exact columns and interpretation.

---

## Outputs

The scripts write experiment outputs beneath the output directories passed to them or configured in their source code. The standard paths referenced by the runners are:

| Experiment | Output location |
|---|---|
| RQ1 | `/data/rq1` |
| RQ2 | `/data/rq2` |
| RQ3 | `/data/rq3` |
| BM25 runs | `/data/beir-bm25-runs` |
| RQ4 | `/data/rq4` |
| RQ5 | `/data/rq5` |

Several speed-test scripts save CSV files. RQ1 also saves intermediate per-query data used by subsequent evaluation steps. Keep the generated data between experiment stages: for example, RQ2 depends on results produced by RQ1, while RQ4 and RQ5 depend on candidate runs being available.

The output directories are mounted from the host through `../see-data`, so results remain available after the container exits.

---

## Reproducibility notes and troubleshooting

### Run commands in the expected working directory

The shell scripts refer to files using paths such as `src/...`. Run them from the repository root, not from inside `src/`.

### Check external model files

The repository does not contain the external eeMB checkpoints referenced by the scripts. Confirm that the expected model directories exist under `/data/models/eemb/` before running RQ3 or RQ4.

### Check dataset availability

The experiments rely on `ir_datasets` identifiers and cached/downloadable dataset content. Confirm that the required datasets are available in the environment and that the dataset identifier used by the script is supported by your installed version.

### Check candidate runs

RQ4 and RQ5 load candidate scored-document files from the configured score-document directory. Run the BM25 generation script first if the expected BEIR run files are not already present.

### Adjust batch size to GPU memory

The supplied scripts commonly use batch size `128` or `1024` depending on the task. Large batches can exceed GPU memory. Reduce the batch size if you encounter CUDA out-of-memory errors.

### Check GPU access inside Docker

If PyTorch cannot see the GPU, check the host NVIDIA driver, NVIDIA Container Toolkit, Docker GPU configuration, and the device argument passed to the script.

### Allow sufficient shared memory and disk space

The documented Docker command requests `--shm-size 100G`. The datasets, model caches, intermediate tensors, and experiment outputs can also require substantial disk space.

### Run the stages in order

A practical order for reproducing the complete experiment suite is:

1. Prepare the environment, datasets, and model checkpoints.
2. Run RQ1 to create the initial sample and similarity results.
3. Run RQ2 using the RQ1 results.
4. Run RQ3.
5. Generate the BEIR BM25 candidate runs.
6. Run RQ4.
7. Run RQ5.

Some experiments can be run independently if their required inputs already exist. Check the relevant script before skipping a stage.

### Reproducibility and configuration

The supplied shell scripts contain fixed model names, dataset identifiers, GPU settings, batch sizes, output paths, and experiment parameters. Results may differ if these settings, model revisions, package versions, hardware, or dataset versions differ from those used in the paper.

---

## Acknowledgements and related implementation

The `src/eemb/` directory contains code copied and adapted from the [earlyexiting-monobert project](https://github.com/castorini/earlyexiting-monobert/) to support reproducibility within this repository. The local changes are described in [`src/eemb/README.md`](src/eemb/README.md).

Please also consult the original paper and the upstream implementations when interpreting the experimental methodology and code provenance.

---

## License

See the [`LICENSE`](LICENSE) file for the license applicable to this repository. The `src/eemb/` directory includes adapted third-party code; refer to its accompanying README and the upstream project for provenance and applicable terms.
