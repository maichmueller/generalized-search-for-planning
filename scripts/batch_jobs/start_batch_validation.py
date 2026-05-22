import os
import subprocess
from pathlib import Path

import fire
from gitdb.util import chmod
from plangolin.gsp import Model
import tempfile

# Get parent directory of the script's folder
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
os.chdir("../../") # get to root plangolin folder

def run_experiment(models,
    problem_path,
    problem,
    output_file):
    return (f'--models={",".join(models)} '
            f'--problem_path={problem_path} '
            f'--problem={problem} '
            f'--output_file={output_file}')

def run_total(params_list):
    template_file = "scripts/batch_jobs/val_slurm_template.sh"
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
    model_file,
    output_file,
):
    print(os.getcwd())
    if output_file is None:
        raise ValueError("output_file cannot be None")
    if model_file is None:
        raise ValueError("model_file cannot be None")
    with open(model_file) as f:
        model_folders = [line.strip() for line in f]



    collect_params_list = []

    groups = {}
    for m in model_folders:
        p = m.split("_")[0]
        if p not in groups:
            groups[p] = []
        groups[p].append(m)


    for g in groups:
        models = groups[g]
        model = Model.load_from_folder("out/model/" + models[0])
        data_folder = Path(model.domain.filepath).parent

        problem_folder = str(data_folder.parent).replace("data/pddl_domains/", "")

        collect_params_list.append(run_experiment(models, problem_folder, data_folder.name, output_file))
    run_total(collect_params_list)

if __name__ == "__main__":
    fire.Fire(main)
