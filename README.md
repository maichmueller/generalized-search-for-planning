# Learning to Search and Searching to Learn for Generalization in Planning

This repository contains the code and instructions to reproduce the experiments from the paper *"Learning to Search and Searching to Learn for Generalization in Planning"*.

## Hardware & Runtime

All training runs were performed on **1× NVIDIA L40S** for **12 hours**, using **4 parallel data-generation processes** and **1 parallel validation process**.

## Installation

Requires **Python 1.12**.

```bash
pip install --no-cache-dir -e .
```

## Logging

Experiments are tracked with [Weights & Biases](https://wandb.ai/). Make sure you are logged in — tracking will start automatically.

To use a custom W&B project, edit `train.py`.

---

## Training

### Single run

```bash
python scripts/train.py --data_path "ipc-demo" --problem "blocksworld"
```

### Batch (Slurm)

Launches 5 training runs per domain across all domains in `ipc-demo`. Model names are appended one by one to the specified output file.

```bash
python scripts/batch_jobs/start_batch_train.py \
    --problem_folder "ipc-demo" \
    --output_file "experiments/ipc-demo.txt" \
    --nr_runs 5
```

---

## Validation

Validation is used to select the **best** model per domain, which is then used for testing.

### Batch (Slurm)

```bash
python scripts/batch_jobs/start_batch_validation.py \
    --model_file "experiments/ipc-demo.txt" \
    --output_file "experiments/ipc-demo_selected.txt"
```

---

## Testing

### Single run

```bash
python scripts/evaluate.py \
    --model "blocksworld_15-05_13-49-28_55" \
    --problem_path "ipc-demo" \
    --problem "blocksworld" \
    --subdir "test/hard" \
    --search_fn "greedy" \
    --save_plan True
```

### Batch (Slurm)

```bash
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments/ipc-demo_selected.txt" \
    --output_dir "experiments/ipc-demo" \
    --search_fn "greedy"
```

---

## Reproducing the Paper Experiments

Run the steps below in order. Wait for each stage to fully complete before starting the next.

### 1. Train

```bash
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023"           --output_file "experiments2/ipc-2023.txt"           --nr_runs 5
python scripts/batch_jobs/start_batch_train.py --problem_folder "lifted_her"         --output_file "experiments2/lifted_her.txt"         --nr_runs 5
python scripts/batch_jobs/start_batch_train.py --problem_folder "puzzle_benchmarks"  --output_file "experiments2/puzzle_benchmarks.txt"  --nr_runs 5
```

### 2. Validate (select best models)

```bash
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023.txt"          --output_file "experiments2/ipc-2023_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/lifted_her.txt"        --output_file "experiments2/lifted_her_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/puzzle_benchmarks.txt" --output_file "experiments2/puzzle_benchmarks_selected.txt"
```

### 3. Evaluate

**IPC-2023**

```bash
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023_selected.txt" \
    --output_dir "experiments2/ipc-2023" \
    --search_fn "greedy"

python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023_selected.txt" \
    --output_dir "experiments2/ipc-2023" \
    --search_fn "wa*2"
```

**Lifted HER**

```bash
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/lifted_her_selected.txt" \
    --output_dir "experiments2/lifted_her" \
    --search_fn "greedy"

python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/lifted_her_selected.txt" \
    --output_dir "experiments2/lifted_her" \
    --search_fn "wa*2"
```

**Puzzle Benchmarks**

These runs use a higher expansion budget and longer time limit:

```bash
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/puzzle_benchmarks_selected.txt" \
    --output_dir "experiments2/puzzle_benchmarks" \
    --search_fn "greedy" \
    --max_expansions 100000 \
    --time_limit_s 18000

python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/puzzle_benchmarks_selected.txt" \
    --output_dir "experiments2/puzzle_benchmarks" \
    --search_fn "wa*2" \
    --max_expansions 100000 \
    --time_limit_s 18000

python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/puzzle_benchmarks_selected.txt" \
    --output_dir "experiments2/puzzle_benchmarks" \
    --search_fn "gbfs" \
    --max_expansions 100000 \
    --time_limit_s 18000

python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/puzzle_benchmarks_selected.txt" \
    --output_dir "experiments2/puzzle_benchmarks" \
    --search_fn "wa*2_32" \
    --max_expansions 100000 \
    --time_limit_s 18000

python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/puzzle_benchmarks_selected.txt" \
    --output_dir "experiments2/puzzle_benchmarks" \
    --search_fn "gbfs_32" \
    --max_expansions 100000 \
    --time_limit_s 18000
```

---

## Ablations (IPC-2023)

Three ablations are reported in the paper: `deadend`, `pathbounds`, and `sampling`.

### 1. Train

```bash
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments2/ipc-2023-deadend.txt"    --nr_runs 5 --ablation "deadend"
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments2/ipc-2023-pathbounds.txt" --nr_runs 5 --ablation "pathbounds"
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments2/ipc-2023-sampling.txt"   --nr_runs 5 --ablation "sampling"
```

### 2. Validate

```bash
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023-deadend.txt"    --output_file "experiments2/ipc-2023-deadend_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023-pathbounds.txt" --output_file "experiments2/ipc-2023-pathbounds_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023-sampling.txt"   --output_file "experiments2/ipc-2023-sampling_selected.txt"
```

### 3. Evaluate

For each ablation, run both `greedy` and `wa*2`:

```bash
# Deadend
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023-deadend_selected.txt" \
    --output_dir "experiments2/ipc-2023-deadend" \
    --search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023-deadend_selected.txt" \
    --output_dir "experiments2/ipc-2023-deadend" \
    --search_fn "wa*2"

# Pathbounds
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023-pathbounds_selected.txt" \
    --output_dir "experiments2/ipc-2023-pathbounds" \
    --search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023-pathbounds_selected.txt" \
    --output_dir "experiments2/ipc-2023-pathbounds" \
    --search_fn "wa*2"

# Sampling
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023-sampling_selected.txt" \
    --output_dir "experiments2/ipc-2023-sampling" \
    --search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
    --model_file "experiments2/ipc-2023-sampling_selected.txt" \
    --output_dir "experiments2/ipc-2023-sampling" \
    --search_fn "wa*2"
```