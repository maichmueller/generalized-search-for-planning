import os
import subprocess

import fire
import tempfile

# Get parent directory of the script's folder
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
os.chdir("../../") # get to root plangolin folder

def run_experiment(problem_folder,
    problem,
    output_file,
    ablation):
    # sbatch
    print(f"Running experiment: {problem}")
    print(f"Saving model name in: {output_file}")

    return (f'--data_path={problem_folder} '
            f'--write_save_path=True '
            f'--write_save_loc={output_file} '
            f'--problem={problem} '
            f'--ablation={ablation}')

def run_total(params_list):
    template_file = "scripts/batch_jobs/train_slurm_template.sh"
    with open(template_file, "r") as f:
        template = f.read()
    # Replace placeholders
    max_index = len(params_list) - 1
    # Format params for Bash array
    bash_params = " ".join(f'"{p}"' for p in params_list)

    script_content = template.replace("[MAX_INDEX]", str(max_index))
    script_content = script_content.replace("[PARAMS_LIST]", bash_params)

    with tempfile.NamedTemporaryFile(mode='w', suffix=".sh", delete=False) as tmp:
        tmp.writelines(script_content)
        tmp_path = tmp.name

    # Submit it using sbatch
    print(f"sbatch {str(tmp_path)}")
    result = subprocess.run(["sbatch", str(tmp_path)], capture_output=True, text=True)

    print(result.stdout)
    print(result.stderr)

def main(
    problem_folder,
    output_file,
    nr_runs=5,
    ablation=None,
):
    if problem_folder is None:
        raise ValueError("problem_folder cannot be None")
    if output_file is None:
        raise ValueError("problem_folder cannot be None")

    experiments = os.listdir("data/pddl_domains/" + problem_folder)

    collect_params_list = []
    for m in experiments:
        for _ in range(nr_runs):
            collect_params_list.append(run_experiment(problem_folder, m, output_file, ablation))
    run_total(collect_params_list)

if __name__ == "__main__":
    fire.Fire(main)
