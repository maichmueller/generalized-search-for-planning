# %%
import os
import sys
import gc
from pathlib import Path
import multiprocessing as mp

import fire
import torch
import pandas as pd
import tqdm

from plangolin.gsp import Model
from plangolin.gsp.search import rollouts
from plangolin.data_layout import InputData

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PARENT_DIR = SCRIPT_DIR.parent
os.chdir(PARENT_DIR)


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------
def eval_individual(
    problem_id=0,
    model="",
    problem_path="pushkoban_eval",
    subdir="validation",
    max_expansions=1_000,
    time_limit_s=60 * 60,
):
    gc.collect()

    data_loader = InputData(
        problem_path,
        test_dir=subdir,
        root_dir=PARENT_DIR,
        test_instances="all",
    )

    try:
        worker_id = mp.current_process()._identity[0] - 1
    except Exception:
        worker_id = 0

    if torch.cuda.is_available():
        device_id = worker_id % torch.cuda.device_count()
        device = torch.device(f"cuda:{device_id}")
    else:
        device = torch.device("cpu")

    model = Model.load_from_folder(f"out/model/{model}")
    model = model.to(device)

    df_output = rollouts(
        [data_loader.test_problems[problem_id]],
        model,
        max_expansions,
        time_limit_s=time_limit_s,
        policy=False,
        closed=True,
        stochastic=False,
        compute_rmse=True,
    )

    return df_output


def start_eval_individual(args):
    return eval_individual(*args)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main(
    models,
    problem_path="ipc-demo",
    problem="blocksworld",
    processes=5,
    output_file=None,
):
    """
    Args:
        models: comma-separated list of model paths
                e.g. "m1/best,m2/best"
    """

    models = [m.strip() for m in models.split(",")]

    print("Evaluating models:")
    for m in models:
        print("  ", m)

    print(f"Problem path: {problem_path}")
    print(f"Problem name: {problem}")

    problem_path = Path(problem_path) / problem
    validation_dir = Path("data/pddl_domains") / problem_path / "validation"
    problems = os.listdir(validation_dir)

    best_model = ""
    best_solve_rate = 0
    best_steps = 0
    best_rmse = 0

    for model in models:
        with mp.get_context("spawn").Pool(processes) as pool:
            results = list(
                tqdm.tqdm(
                    pool.imap(
                        start_eval_individual,
                        [
                            (i, model + "/best", str(problem_path))
                            for i in range(len(problems))
                        ],
                    ),
                    total=len(problems),
                )
            )

        df_output = pd.concat(results, ignore_index=True)
        solved_df = df_output[df_output["solved"] == 1]

        print(
            model,
            len(solved_df),
            solved_df["steps"].sum(),
            solved_df["rmse"].mean(),
        )

        if best_model == "" or best_solve_rate < len(solved_df) or (
            best_solve_rate == len(solved_df) and
            best_steps > solved_df["steps"].sum()
        ) or (
            best_solve_rate == len(solved_df) and
            best_steps == solved_df["steps"].sum() and
            best_rmse > solved_df["rmse"].mean()
        ):
            best_model = model
            best_solve_rate = len(solved_df)
            best_steps = solved_df["steps"].sum()
            best_rmse = solved_df["rmse"].mean()
    print("Best model: ", best_model)
    if output_file:
        path = Path(output_file)
        with path.open("a", encoding="utf-8") as f:
            f.write(f"{best_model}\n")


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    fire.Fire(main)
