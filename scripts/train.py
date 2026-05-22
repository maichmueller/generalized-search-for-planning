# %%
import multiprocessing as mp_std
import os
import random
import socket
from datetime import datetime
from pathlib import Path

import torch
import fire
import torch.multiprocessing as mp

from plangolin.gsp import Model
from plangolin.gsp.worker import trainer, validation_process, worker_process
from plangolin.data_layout import InputData


def main(
    data_path="ipc-demo",
    problem="blocksworld",
    write_save_path=False,
    write_save_loc="",
    num_workers=5,
    validation=True,
    ablation=None,
):
    mp.set_start_method("spawn", force=True)
    # mp.set_sharing_strategy("file_system")  # seems to be very important

    print("Hostname:", socket.gethostname())

    import wandb

    wandb.login()

    # for internal usage within i6 only.
    #if "desk-" in socket.gethostname():
    #    os.chdir("..")
    #    pass

    data_path = f"{data_path}/{problem}"
    data_loader = InputData(data_path)

    save_path = Path(
        "out/model/"
        + problem
        + "_"
        + datetime.now().strftime("%d-%m_%H-%M-%S")
        + "_"
        + str(random.randint(0, 100))
    )

    if write_save_path:
        path = Path(write_save_loc)

        with path.open("a", encoding="utf-8") as f:
            f.write(f"{str(save_path).split('/')[-1]}\n")

    run = wandb.init(
        project="generalized-search-for-planning",
        name=str(save_path).split("/")[-1],
    )
    wandb_queue = mp_std.Queue()
    chunk_queue = mp_std.Queue(maxsize=20)

    model = Model.create_new(
        data_loader.domain,
        attn_pooling=False,
        embedding_size=32,
        num_layer=30,
        encoding="default",
    )
    model.save_to_folder(save_path)

    old_model = Model.load_from_folder(save_path)
    num_processes = num_workers

    processes = []
    for rank in range(num_processes):
        p = mp.Process(
            target=worker_process,
            args=(rank, save_path, data_path, wandb_queue, chunk_queue, ablation),
        )
        p.start()
        processes.append(p)

    # validation process
    if validation:
        p = mp.Process(
            target=validation_process,
            args=(save_path, data_path, wandb_queue),
        )
        p.start()
        processes.append(p)

    trainer(model, old_model, save_path, chunk_queue, wandb_queue, ablation)


if __name__ == "__main__":
    fire.Fire(main)
