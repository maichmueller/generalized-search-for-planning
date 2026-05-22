# %%
import os
import sys
from pathlib import Path

import fire
import torch

from plangolin.gsp import Model
from plangolin.gsp.search import gbfs_value, rollouts, gbfs_value_batch, gbfs_value_heuristic
from plangolin.data_layout import InputData

# Get parent directory of the script's folder
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(script_dir)

os.chdir(parent_dir)
import gc

# %%
import multiprocessing as mp

# %%
import pandas as pd
import tqdm
import pymimir

search_type = {
    "greedy": None,
    "gbfs": lambda x, y, z, d, e: gbfs_value(x, y, z, d, e, weight=0.0, weight2=1),
    "gbfs_32": lambda x, y, z, d, e: gbfs_value_batch(x, y, z, d, e, batch_size=32, weight=0.0, weight2=1),
    "a*": lambda x, y, z, d, e: gbfs_value(x, y, z, d, e, weight=1, weight2=1),
    "wa*2": lambda x, y, z, d, e: gbfs_value(x, y, z, d, e, weight=1, weight2=2),
    "wa*2_32": lambda x, y, z, d, e: gbfs_value_batch(x, y, z, d, e, batch_size=32, weight=1, weight2=1),
    "wa*1.5": lambda x, y, z, d, e: gbfs_value(x, y, z, d, e, weight=1, weight2=1.5),
    "wa*2_hff": lambda x, y, z, d, e: gbfs_value_heuristic(x, y, pymimir.FFHeuristic, d, e, weight=1, weight2=2),
    "wa*2_hmax": lambda x, y, z, d, e: gbfs_value_heuristic(x, y, pymimir.MaxHeuristic, d, e, weight=1, weight2=2),
}


def eval_individual(
    problem_id=0,
    model="",
    problem_path="pushkoban_eval",
    subdir="test",
    mode=None,
    save_plan = True,
    max_expansions=10_000,
    time_limit_s=60 * 60 * 1,
):
    gc.collect()
    data_loader = InputData(
        problem_path, test_dir=subdir, root_dir=parent_dir, test_instances="all"
    )
    try:
        worker_id = mp.current_process()._identity[0] - 1
    except:
        worker_id = 0
    # Even workers → cuda:1, odd workers → cuda:0
    if torch.cuda.is_available():
        device_id = worker_id % torch.cuda.device_count()
        device = torch.device(f"cuda:{device_id}")
    else:
        device = torch.device("cpu")

    model = Model.load_from_folder(f"out/model/{model}")
    model = model.to(device)

    if mode is None:
        mode = "greedy"
    search_fn = search_type[mode]

    if len(data_loader.test_problems) <= problem_id:
        return None

    try:
        df_output = rollouts(
            [data_loader.test_problems[problem_id]],
            model,
            max_expansions,
            time_limit_s=time_limit_s,
            policy=False,
            closed=True,
            stochastic=False,
            func=search_fn,
            save_plan=save_plan
        )
    except:
        df_output = None

    return df_output


def start_eval_individual(args):
    return eval_individual(*args)


def main(
    model="blocksworld_15-05_13-49-28_55",
    problem_path="ipc-demo",
    problem="blocksworld",
    subdir="test",
    processes=30,
    search_fn="greedy",
    output_dir=None,
    save_plan=True,
    max_expansions=10_000,
    time_limit_s=60 * 60 * 1,
):
    # Your evaluation logic goes here
    print(f"Evaluating model: {model}")
    print(f"Problem path: {problem_path}")
    print(f"Problem name: {problem}")
    print(f"subdir: {subdir}")

    output_file = None
    if output_dir is not None:
        output_file = (
            f"{model.replace('/', '_')}-{subdir.replace('/', '-')}-{search_fn}.csv"
        )
        output_file = Path(output_dir) / output_file
        print(f"Saving Output: {output_file}")

    problem_path = Path(problem_path) / problem
    print(parent_dir)
    problems = os.listdir(Path("data/pddl_domains/") / problem_path / subdir)

    with mp.get_context("spawn").Pool(processes) as pool:
        # imap returns an iterator — wrap THAT in tqdm
        results = list(
            tqdm.tqdm(
                pool.imap(
                    start_eval_individual,
                    [
                        (x, model, str(problem_path), subdir, search_fn, save_plan, max_expansions, time_limit_s)
                        for x in range(len(problems))
                    ],
                ),
                total=len(problems),
            )
        )
    df_output = pd.concat([r for r in results if r is not None])

    if output_file is not None:
        if not output_file.parent.exists():
            output_file.parent.mkdir(parents=True)
        df_output.to_csv(output_file, index=False)
    print(df_output.to_csv(index=False))


if __name__ == "__main__":
    fire.Fire(main)
