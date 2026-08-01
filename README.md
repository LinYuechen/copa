# COPA

This repository is the cleaned implementation used for the paper's main COPA experiments. It was reorganized from the development repository and uses independent file and entry-point names.

## Repository layout

```text
COPA/
├── data/                         # JSON splits only
├── scripts/
│   ├── run_copa_training.sh
│   └── run_copa_evaluation.sh
├── src/
│   ├── copa_data.py
│   ├── copa_evaluate.py
│   ├── copa_modeling.py
│   └── copa_train.py
├── environment.yml
└── README.md
```

## Environment

```bash
conda env create -f environment.yml
conda activate copa
```

The environment name is `copa`. The environment file contains no machine-specific installation prefix.

## Training

Set the backbone to a local model directory or a model identifier, then run:

```bash
export MODEL_NAME_OR_PATH=/path/to/Llama-3.1-8B
bash scripts/run_copa_training.sh
```

Weights & Biases is disabled by default and no API credential is stored in the repository. Checkpoints and metrics are written under `outputs/`, which is ignored by Git.

## Few-shot evaluation

```bash
export COPA_CHECKPOINT=/path/to/checkpoint
bash scripts/run_copa_evaluation.sh
```

The default protocol evaluates the four reported tasks at 2, 3, 4, and 5 shots, exhaustively enumerating all legal orders up to 120.

## Many-shot evaluation

The same evaluator supports 10--60-shot evaluation:

```bash
python src/copa_evaluate.py \
  --model_path /path/to/checkpoint \
  --data_path /path/to/manyshot_test.json \
  --output_dir outputs/manyshot \
  --shots 10 20 30 40 50 60 \
  --max_perm_num 120 \
  --max_seq_len 100000 \
  --batch_size 1
```

The supplied data file must contain at least 60 demonstrations for every evaluated instance. Use `--tasks` to override the default four-task list.