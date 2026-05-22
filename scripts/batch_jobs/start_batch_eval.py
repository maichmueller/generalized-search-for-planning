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
os.chdir("../../") # get to root folder

def run_experiment(model,
    output_dir,
    problem_path,
    problem,
    subdir="test",
    search_fn="all",
    max_expansions=10_000,
    time_limit_s=60 * 60 * 1,):
    # sbatch
    print(f"Running experiment: {model}, {subdir}, {search_fn}")
    print(f"Saving in output_dir: {output_dir}")

    return (f'--model={model} '
            f'--problem_path={problem_path} '
            f'--problem={problem} --subdir={subdir} '
            f'--search_fn={search_fn} '
            f'--output_dir={output_dir} '
            f'--max_expansions={max_expansions} '
            f'--time_limit_s={time_limit_s} ')

def run_total(params_list):
    template_file = "scripts/batch_jobs/eval_slurm_template.sh"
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
    output_dir,
    select_best=False,
    subdir="test",
    search_fn="all",
    max_expansions=10_000,
    time_limit_s=60 * 60 * 1,
):
    search_fns = ["greedy", "probe64", "gbfs", "a*", "wa*2", "wa*1.5", "wa*2_hmax", "wa*2_hff"]

    if output_dir is None:
        raise ValueError("output_dir cannot be None")
    if model_file is None:
        raise ValueError("model_file cannot be None")

    best_postfix = ""
    if select_best:
        best_postfix = "/best"
    with open(model_file) as f:
        model_folders = [line.strip() + best_postfix for line in f]

    collect_params_list = []
    for m in model_folders:
        model = Model.load_from_folder("out/model/" + m)
        data_folder = Path(model.domain.filepath).parent
        #data_folder = Path("data/pddl_domains/pushworld/level1")

        problem_folder = str(data_folder.parent).replace("data/pddl_domains/", "")

        additional_subdirs = []
        for f in os.listdir(data_folder / subdir):
            if os.path.isdir(data_folder / subdir / f):
                additional_subdirs.append(f"{subdir}/{f}")
        if len(additional_subdirs) == 0:
            additional_subdirs = [subdir]

        tmp_search_fns = [search_fn]
        if search_fn == "all":
            tmp_search_fns = search_fns
        for s in tmp_search_fns:
            for subdir_tmp in additional_subdirs:
                collect_params_list.append(run_experiment(m, output_dir, problem_folder, data_folder.name, subdir_tmp, s, max_expansions, time_limit_s))
    run_total(collect_params_list)

if __name__ == "__main__":
    fire.Fire(main)
