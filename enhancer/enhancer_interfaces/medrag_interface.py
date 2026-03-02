import glob
import numpy as np
import pandas as pd
import os
import re
import ast
import time
import json
import multiprocessing as mp
from typing import List, Tuple, Dict, Union, Optional
from huggingface_hub import login
import configparser
from src.medrag import MedRAG
import torch

from utils.checkpoint.checkpoint import *
from utils.directory_manager.directory_manager import DirectoryManager
from utils.log_manager.log_manager import *
from utils.decorator_definition import *
from utils.common_variables import *
from utils.integrity_constraint_manager.integrity_constraint_manager import IntegrityConstraintManager
from enhancer.enhancer_interfaces.utils.dataset_prompt_factory import DatasetPromptFactory
from enhancer.enhancer_interfaces.utils.answer_processing import *

absolute_path = os.path.dirname(__file__)
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")
data_path = os.path.join(absolute_path, f"..{os.sep}data{os.sep}")
corpus_path = os.path.join(absolute_path, f"..{os.sep}..{os.sep}corpus{os.sep}")
cache_path = os.path.join(absolute_path, f"..{os.sep}..{os.sep}..{os.sep}vast{os.sep}")
main_path = os.path.join(absolute_path, f"..{os.sep}..{os.sep}")


# Multiprocessing worker function
def medrag_worker(worker_id, gpu_group, rows, config):
    # ---- logging ----
    lm = LogManager(f"worker{worker_id}_gpus{'_'.join(map(str, gpu_group))}")
    lm.printl(f"Worker {worker_id} using GPUs {gpu_group} starting with {len(rows)} rows")

    # ---- set visible GPUs ----
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpu_group))

    # IMPORTANT: inside worker, GPU indices start from 0
    torch.cuda.set_device(0)
    # Compute K locally
    print_K:int = max(1, int(0.01 * len(rows)))


    medrag = MedRAG(**config["medrag_init"])
    dataset_prompt = DatasetPromptFactory.create(config["dataset_prefix"])

    for chunk_idx, (i, row) in enumerate(rows):
        with measure_time(lm, when_print='every_K', i=chunk_idx, K=print_K, label=f"[GPU {gpu_group}] Answered patient {str(chunk_idx+1)}/{str(len(rows))} - original_index: {row['original_index']}"):
            question, options = dataset_prompt.build_question(row, return_options=config['return_options'])
            # lm.printl(f"[GPU {gpu_group}] Question: {question}")
            answer, snippets, scores = medrag.answer(question, options, k=config['rag_K_documents'])
            # lm.printl(f"[GPU {gpu_group}] Answer: {answer}")
            processed = process_medrag_answer(lm, config['info'], answer, snippets, scores, row, ind, i)

            df_out = pd.DataFrame([processed])
            gpu_file = f"{config['output_path']}{config['enhancer_name']}_gpu{worker_id}.csv"
            df_out.to_csv(gpu_file, mode="a", header=not os.path.exists(gpu_file), index=False)

class MedRagInterface:
    def __init__(self, lm: LogManager, ch: Checkpoint, icm: IntegrityConstraintManager, dm: DirectoryManager,
                 dataset_prefix: str, enhancer_name: str, llm_name: str, rag: bool, retriever_name: str, corpus_name: str, rag_K_documents: int, return_options: bool,
                 output_path: str, cuda_visible_devices: str = None, parallel: bool = False):
        self.medrag: MedRAG = None
        self.ch: Checkpoint = ch
        self.lm: LogManager = lm

        self.icm: IntegrityConstraintManager = icm
        self.dm: DirectoryManager = dm

        self.dataset_prefix: str = dataset_prefix
        self.dataset: str = f"{self.dataset_prefix}_preprocessed.csv"
        self.info: Dict[str, Union[str, List[str]]] = df_info[self.dataset_prefix]

        self.enhancer_name: str = enhancer_name

        self.llm_name: str = llm_name
        self.rag: bool = rag
        self.retriever_name: str = retriever_name
        self.corpus_name: str = corpus_name
        self.rag_K_documents: int = rag_K_documents
        self.return_options: bool = return_options
        self.to_update: bool = None # If True, update main dataframe; if False, save in temp path

        self.output_path: str = output_path

        self.cuda_visible_devices: str = cuda_visible_devices
        self.parallel: bool = parallel

        if not self.parallel and self.cuda_visible_devices is not None:
            # Select GPUs
            os.environ["CUDA_VISIBLE_DEVICES"] = self.cuda_visible_devices
            # Verify GPU selection
            self.lm.printl(f"Number of GPUs selected: {str(torch.cuda.device_count())}")
        
        self.cuda_devices = (
            [int(x) for x in self.cuda_visible_devices.split(",")]
            if self.cuda_visible_devices else [0]
        )

    @log_method
    def __login(self) -> None:
        config = configparser.ConfigParser()
        config.read(f"{main_path}config.ini")

        HUGGINGFACE_TOKEN = config.get("huggingface", "token", fallback=None)

        if not HUGGINGFACE_TOKEN:
            raise ValueError("Huggingface token not found in config.ini")
        login(HUGGINGFACE_TOKEN)
        
    def __export_worker_config(self):
        return {
            "dataset_prefix": self.dataset_prefix,
            "output_path": self.output_path,
            "enhancer_name": self.enhancer_name,
            "info": self.info,
            "output_path": self.output_path,
            "rag_K_documents": self.rag_K_documents,
            "return_options": self.return_options,
            'to_update': self.to_update,
            "medrag_init": {
                "llm_name": llms_map[self.llm_name],
                "rag": self.rag,
                "retriever_name": self.retriever_name,
                "corpus_name": self.corpus_name,
                "corpus_cache": True,
                "db_dir": corpus_path,
                "cache_dir": cache_path,
            }
        }
    

    @log_method
    def __run_sequential(self, rows_to_process):
        print_K = int(0.01 * len(rows_to_process))
        for i, row in rows_to_process:
            original_index = row["original_index"]
            with measure_time(self.lm, when_print='every_K', i=i, K=print_K, label=f"Answered patient {str(i+1)}/{str(len(rows_to_process))} - original_index: {original_index}"):
                self.dataset_prompt = DatasetPromptFactory.create(self.dataset_prefix)
                question, options = self.dataset_prompt.build_question(row, return_options=self.return_options)

                answer, snippets, scores = self.medrag.answer(question=question, options=options, k=self.rag_K_documents)
                new_row = process_medrag_answer(self.lm, self.info, answer, snippets, scores, row, ind, i)
                # Save / update dataframe
                if self.to_update:
                    self.ch.update_dataframe(new_row, f"{self.output_path}{self.enhancer_name}_df.csv")
                else:
                    new_row_df = pd.DataFrame([new_row])
                    self.ch.save_dataframe(new_row_df, f"{self.dm.temp_answer_path}index_{str(int(row[ind]))}_{self.enhancer_name}.csv")

    @staticmethod
    def __gpu_sort_key(filename: str) -> int:
        # Extract the GPU ID number from the filename
        match = re.search(r"_gpu(\d+)\.csv$", filename)
        return int(match.group(1)) if match else -1


    @log_method
    def __merge_parallel_outputs(self):
        files = glob.glob(f"{self.output_path}{self.enhancer_name}_gpu*.csv")
        # Sort files by name (lexicographically)
        files = sorted(files, key=self.__gpu_sort_key)

        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(f"{self.output_path}{self.enhancer_name}_df.csv", index=False)


    @log_method
    def __run_parallel(self, rows_to_process):
        gpu_list = self.cuda_devices
        gpus_per_worker = 2

        # ---- build GPU groups ----
        gpu_groups = [
            gpu_list[i:i + gpus_per_worker]
            for i in range(0, len(gpu_list), gpus_per_worker)
        ]

        num_workers = len(gpu_groups)

        self.lm.printl(f"Running parallel on GPU groups: {gpu_groups}")

        # ---- split rows per worker ----
        chunks = [rows_to_process[i::num_workers] for i in range(num_workers)]

        processes = []
        for worker_id, (gpu_group, chunk) in enumerate(zip(gpu_groups, chunks)):
            p = mp.Process(target=medrag_worker, args=(worker_id, gpu_group, chunk, self.__export_worker_config()),
                name=f"Worker-{worker_id}-GPUs{'_'.join(map(str, gpu_group))}")
            p.start()
            processes.append(p)

        for p in processes:
            p.join()
            self.lm.printl(f"Process {p.name} has finished.")

        self.__merge_parallel_outputs()



    # PUBLIC
    # ------------------------------------------------------------------------------------------------------------------
    def set_to_update(self, to_update: bool):
        self.to_update = to_update

    @log_method
    def initialize_medrag(self):
        if self.parallel:
            return  # workers initialize themselves
        # Login to HuggingFace
        self.__login()
        # Initialize MedRAG
        
        with measure_time(self.lm, label="initialize_medrag"):
            # "mistralai/Mixtral-8x7B-Instruct-v0.1"
            self.medrag: MedRAG = MedRAG(llm_name=llms_map[self.llm_name], rag=self.rag,
                                         retriever_name=self.retriever_name,
                                         corpus_name=self.corpus_name, corpus_cache=True, db_dir=corpus_path, cache_dir=cache_path)

    @log_method
    def run_medrag(self, rows_to_process: List[Tuple[int, pd.Series]]):
        if not self.parallel:
            self.__run_sequential(rows_to_process)
        else:
            self.__run_parallel(rows_to_process)
