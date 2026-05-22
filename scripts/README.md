Here are all the commands to reproduce the experiments in "Learning to Search and Searching to Learn for Generalization in Planning"

A few things at the beginning: All training was done for 12 hours on 1xNVIDIA L40S with 4 parallel data generation processes and 1 parallel validation process.

Logging / Tracking:
We use WANDB to track the experiments, you need to be logged in and it will start tracking automatically.
If you want to set a custom project you need to edit train.py

Single Training:
python scripts/train.py --data_path "ipc-demo" --problem "blocksworld"

Batch (Slurm) Training:
- this will run 5 training runs with the same starting script on all the domains in ipc-dem and save the model name 1 by 1 in
- ipc-demo.txt
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-demo" --output_file "experiments/ipc-demo.txt" --nr_runs 5

Validation:

Batch (Slurm) Validation:
- this will run validation tasks on all the models in the model file. The reason to do this is to select the "best" model for each domain to be later used for testing
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments/ipc-demo.txt" --output_file "experiments/ipc-demo_selected.txt"

Testing:
python scripts/evaluate.py \
	--model "blocksworld_15-05_13-49-28_55" \
	--problem_path "ipc-demo" --problem "blocksworld" --subdir "test/hard" \
	--search_fn "greedy" \
	--save_plan True


Batch (Slurm) Testing:
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments/ipc-demo_selected.txt" \
	--output_dir "experiments/ipc-demo" \
	--search_fn "greedy"


Commands in the order to reproduce the experiments we presented in the paper:
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments/ipc-2023.txt" --nr_runs 5
python scripts/batch_jobs/start_batch_train.py --problem_folder "lifted_her" --output_file "experiments/lifted_her.txt" --nr_runs 5
python scripts/batch_jobs/start_batch_train.py --problem_folder "puzzle_benchmarks" --output_file "experiments/puzzle_benchmarks.txt" --nr_runs 5
- wait for completion
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments/ipc-2023.txt" --output_file "experiments/ipc-2023_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments/lifted_her.txt" --output_file "experiments/lifted_her_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments/puzzle_benchmarks.txt" --output_file "experiments/puzzle_benchmarks_selected.txt"
- wait for completion
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023_selected.txt" \
	--output_dir "experiments2/ipc-2023" \
	--search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023_selected.txt" \
	--output_dir "experiments2/ipc-2023" \
	--search_fn "wa\*2"

python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/lifted_her_selected.txt" \
	--output_dir "experiments2/lifted_her" \
	--search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/lifted_her_selected.txt" \
	--output_dir "experiments2/lifted_her" \
	--search_fn "wa\*2"

python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/puzzle_benchmarks_selected.txt" \
	--output_dir "experiments2/puzzle_benchmarks" \
	--search_fn "greedy" \
	--max_expansions 100000 \
	--time_limit_s 18000
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/puzzle_benchmarks_selected.txt" \
	--output_dir "experiments2/puzzle_benchmarks" \
	--search_fn "wa\*2" \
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
	--search_fn "wa\*2_32" \
	--max_expansions 100000 \
	--time_limit_s 18000
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/puzzle_benchmarks_selected.txt" \
	--output_dir "experiments2/puzzle_benchmarks" \
	--search_fn "gbfs_32" \
	--max_expansions 100000 \
	--time_limit_s 18000

Commands to run the ablation on ipc2023:
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments2/ipc-2023-deadend.txt" --nr_runs 5 --ablation "deadend"
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments2/ipc-2023-pathbounds.txt" --nr_runs 5 --ablation "pathbounds"
python scripts/batch_jobs/start_batch_train.py --problem_folder "ipc-2023" --output_file "experiments2/ipc-2023-sampling.txt" --nr_runs 5 --ablation "sampling"
- wait for completion
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023-deadend.txt" --output_file "experiments2/ipc-2023-deadend_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023-pathbounds.txt" --output_file "experiments2/ipc-2023-pathbounds_selected.txt"
python scripts/batch_jobs/start_batch_validation.py --model_file "experiments2/ipc-2023-sampling.txt" --output_file "experiments2/ipc-2023-sampling_selected.txt"
- wait for completion
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023-deadend_selected.txt" \
	--output_dir "experiments2/ipc-2023-deadend" \
	--search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023-deadend_selected.txt" \
	--output_dir "experiments2/ipc-2023-deadend" \
	--search_fn "wa\*2"

python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023-pathbounds_selected.txt" \
	--output_dir "experiments2/ipc-2023-pathbounds" \
	--search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023-pathbounds_selected.txt" \
	--output_dir "experiments2/ipc-2023-pathbounds" \
	--search_fn "wa\*2"

python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023-sampling_selected.txt" \
	--output_dir "experiments2/ipc-2023-sampling" \
	--search_fn "greedy"
python scripts/batch_jobs/start_batch_eval.py \
	--model_file "experiments2/ipc-2023-sampling_selected.txt" \
	--output_dir "experiments2/ipc-2023-sampling" \
	--search_fn "wa\*2"