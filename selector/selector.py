import numpy as np
import pandas as pd
import os
import ast
import re
from rbo import rbo
from sklearn.metrics import classification_report
import matplotlib.pyplot as plt
import seaborn as sns

from utils.checkpoint.checkpoint import *
from utils.directory_manager.directory_manager import DirectoryManager
from utils.log_manager.log_manager import *
from utils.decorator_definition import *
from utils.common_variables import *
from utils.integrity_constraint_manager.integrity_constraint_manager import IntegrityConstraintManager
from typing import List, Tuple, Dict, Union, Optional

absolute_path = os.path.dirname(__file__)
# file_name = os.path.splitext(os.path.basename(__file__))[0]
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")
data_path = os.path.join(absolute_path, f"..{os.sep}data{os.sep}")


class Selector:
    def __init__(self, ch: Checkpoint, lm: LogManager, dataset_prefix: str, model_name: str, model_prefix: str, explainer_name, 
                 enhancer_name: str, llm_name: str, rag: bool, selector_name: str, top_k: int, metric_exp_ranking: str,
                 retriever_name: Optional[str] = 'MedCPT', corpus_name: Optional[str] = 'StatPearls', 
                 th_model_conf: float = 0.7, th_enhancer_conf: float = 0.7, th_rbo: float = 0.5):
        self.en_model = None
        self.ch: Checkpoint = ch
        self.lm: LogManager = lm

        self.icm: IntegrityConstraintManager = IntegrityConstraintManager(lm)
        self.icm.check_dataset(dataset_prefix)
        self.icm.check_enhancer(enhancer_name)
        self.icm.check_llm(llm_name)
        self.icm.check_rag(rag)
        self.icm.check_retriever(retriever_name)
        self.icm.check_corpus(corpus_name)
        self.icm.check_model(model_name)
        self.icm.check_explainer(explainer_name)
        self.icm.check_model_explainer(model_name, explainer_name)
        self.icm.check_selector_name(selector_name)
        self.icm.check_top_k(top_k)
        self.icm.check_metric_exp_ranking(metric_exp_ranking)
        

        self.dm: DirectoryManager = DirectoryManager(lm, results_path, dataset_prefix, model_name=model_name, model_prefix=model_prefix, 
                                                     explainer_name=explainer_name,enhancer_name=enhancer_name, llm_name=llm_name, rag=rag, 
                                                     retriever_name=retriever_name, corpus_name=corpus_name)

        self.dataset_prefix: str = dataset_prefix
        self.dataset: str = f"{self.dataset_prefix}_preprocessed.csv"
        self.info: Dict[str, Union[str, List[str]]] = df_info[self.dataset_prefix]

        self.model_name: str = model_name
        self.model_prefix: str = model_prefix
        self.explainer_name: str = explainer_name
        self.enhancer_name: str = enhancer_name
        
        self.selector_name: str = selector_name
        self.top_k: int = top_k
        self.metric_exp_ranking: str = metric_exp_ranking
        self.metric = f"{self.metric_exp_ranking}_{str(self.top_k)}"
        
        # Selector thresholds
        self.th_model_conf: float = th_model_conf
        self.th_enhancer_conf: float = th_enhancer_conf
        self.th_rbo: float = th_rbo



    def __selector_simple(self, row):
        """
        Simple selector:
        - agree → accept model prediction
        - disagree → abstain

        Creates new columns in the dataframe (row-wise).
        """

        agree = row["agree"]
        model_pred = row[f"{self.model_name}_pred"]

        # --- decision logic
        if agree:
            decision = "ok"
            prediction = model_pred
            use_enhanced_explanation = True
            use_enhancer_explanation = True
        else:
            decision = "abstain"
            prediction = None
            use_enhanced_explanation = False
            use_enhancer_explanation = False

        # --- write new columns
        row[f"{self.selector_name}_decision"] = decision
        row[f"{self.selector_name}_prediction"] = prediction
        row[f"{self.selector_name}_use_enhanced_explanation"] = use_enhanced_explanation
        row[f"{self.selector_name}_use_enhancer_explanation"] = use_enhancer_explanation

        return row

    # PUBLIC
    # ------------------------------------------------------------------------------------------------------------------
   
    @log_method
    def apply_selector(self):
        # Read the DataFrame from the CSV file
        df = self.ch.read_dataframe(f"{self.dm.ev_csv_path}{self.model_name}_{self.explainer_name}_{self.metric}_evaluator_df.csv", dtype=dtype)
        if self.selector_name == 'simple':
            df = df.apply(self.__selector_simple, axis=1)
        
        columns = [
            ind,
            self.info["target"],

            f"{self.model_name}_pred",
            f"{self.model_name}_conf",

            f"{self.enhancer_name}_pred",
            f"{self.metric}",

            f"{self.selector_name}_decision",   # dict output
        ]
        decision_df = df[columns].copy()

        # Save the DataFrame to a CSV file
        self.ch.save_dataframe(decision_df, f"{self.dm.se_csv_path}{self.model_name}_{self.explainer_name}_{self.metric}_{self.selector_name}_selector_df.csv")
