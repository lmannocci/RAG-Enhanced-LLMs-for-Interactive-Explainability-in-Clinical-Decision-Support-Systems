import numpy as np
import pandas as pd
import os
from typing import List, Tuple, Dict, Union, Optional
from huggingface_hub import login
from sklearn.metrics import classification_report


from utils.checkpoint.checkpoint import *
from utils.directory_manager.directory_manager import DirectoryManager
from utils.log_manager.log_manager import *
from utils.decorator_definition import *
from utils.common_variables import *
from utils.integrity_constraint_manager.integrity_constraint_manager import IntegrityConstraintManager

from enhancer.enhancer_interfaces.medrag_interface import MedRagInterface


absolute_path = os.path.dirname(__file__)
# file_name = os.path.splitext(os.path.basename(__file__))[0]
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")
data_path = os.path.join(absolute_path, f"..{os.sep}data{os.sep}")


class Enhancer:
    def __init__(self, ch: Checkpoint, lm: LogManager, dataset_prefix: str, enhancer_name: str, llm_name: str, rag: bool, # mandatory arguments
                 retriever_name: Optional[str] = 'MedCPT', corpus_name: Optional[str] = 'StatPearls',
                 rag_K_documents: Optional[int] = 10, return_options: Optional[bool] = False,
                 output_path: Optional[str] = None,
                 cuda_visible_devices: Optional[str] = "1,2,3", parallel: Optional[bool] = True):
        self.en_model = None
        self.ch: Checkpoint = ch
        self.lm: LogManager = lm

        self.icm: IntegrityConstraintManager = IntegrityConstraintManager(lm)
        self.icm.check_dataset(dataset_prefix)
        # self.icm.check_model(model_name)
        self.icm.check_enhancer(enhancer_name)
        self.icm.check_llm(llm_name)
        self.icm.check_rag(rag)
        self.icm.check_enhancer_rag_combination(enhancer_name, rag)
        self.icm.check_retriever(retriever_name)
        self.icm.check_corpus(corpus_name)


        self.dm: DirectoryManager = DirectoryManager(lm, results_path, dataset_prefix, enhancer_name=enhancer_name, 
                                                     llm_name=llm_name, rag=rag, retriever_name=retriever_name, corpus_name=corpus_name)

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

        if output_path is None:
            self.output_path = self.dm.enhancer_path
        else:
            self.output_path = output_path

        self.cuda_visible_devices = cuda_visible_devices
        self.parallel: bool = parallel

    def __get_test_and_select_columns(self):
        # Read original full dataset and predicted test set
        df_original = self.ch.read_dataframe(f"{data_path}{self.dataset}", dtype=dtype)

        # Round numeric columns to 2 digits
        num_cols = df_original.select_dtypes(include="number").columns
        df_original[num_cols] = df_original[num_cols].round(2)

        # Load saved test split indices
        test_idx = self.ch.read_dataframe(f"{self.dm.dataset_path}test_idx.csv", dtype=dtype)[ind]
        # Extract test_df and train_df from original data
        test_df = df_original[df_original[ind].isin(test_idx)].copy()

        # Only if the dataset is diabetes, we need to filter the test set based on sampled indices
        if self.dataset_prefix == 'diabetes':
            sampled_idx_path = f"{self.dm.dataset_path}sampled_test_idx.csv"
            sampled_test_idx = self.ch.read_dataframe(sampled_idx_path, dtype=dtype)[ind]
            # Filter test_df to only include sampled indices
            test_df = test_df[test_df[ind].isin(sampled_test_idx)].copy()
        elif self.dataset_prefix == 'stroke':
            # Read LabelEncoders
            label_encoders = self.ch.read_object(f"{data_path}{self.dataset_prefix}_label_encoders.pkl")
            # Apply LabelEncoders to categorical columns
            for col, le in label_encoders.items():
                test_df[col] = le.inverse_transform(test_df[col])
        elif self.dataset_prefix == 'liver':
            # Read LabelEncoders
            label_encoders = self.ch.read_object(f"{data_path}{self.dataset_prefix}_label_encoders.pkl")
            # Apply LabelEncoders to categorical columns
            for col, le in label_encoders.items():
                test_df[col] = le.inverse_transform(test_df[col])
        test_df = test_df.reset_index(drop=True)
        
        return test_df 
    
    def set_to_update(self, to_update: bool):
        self.to_update = to_update

    @log_method
    def __filter_rows_to_process(self, df: pd.DataFrame, filter_list_index: Optional[List[int]] = None) -> List[Tuple[int, pd.Series]]:
          
        # ============================
        # 1. PREPARATION (shared)
        # ============================

        # Load checkpoint
        self.lm.printl(f"{self.output_path}{self.enhancer_name}_df.csv")
        if os.path.exists(f"{self.output_path}{self.enhancer_name}_df.csv"):
            medrag_df = self.ch.read_dataframe(f"{self.output_path}{self.enhancer_name}_df.csv", dtype=dtype)
            processed_indices = set(medrag_df['original_index'].tolist())
        else:
            processed_indices = set()

        # Build work list
        rows_to_process = []
        for i, row in df.iterrows():
            original_index = row["original_index"]

            if original_index in processed_indices:
                continue

            if filter_list_index is not None and original_index not in filter_list_index:
                continue

            rows_to_process.append((i, row))

        if len(rows_to_process) == 0:
            self.lm.printl("No rows to process.")
        self.lm.printl(f"Number of rows to process: {len(rows_to_process)}")
        return rows_to_process


    def __clean_df(self, df: pd.DataFrame):
        # 1. empty_ranking_and_rules (feature_importance_ranking == '[]')
        mask_empty = df['feature_importance_ranking'] == '[]'
        removed_empty = pd.DataFrame({
            ind: df[mask_empty][ind],
            "motivation": "empty_ranking_and_rules"
        })
        df = df[~mask_empty]  # drop them

        # 2. ranking_null (feature_importance_ranking is NaN)
        mask_null = df['feature_importance_ranking'].isnull()
        removed_null = pd.DataFrame({
            ind: df[mask_null][ind],
            "motivation": "ranking_null"
        })
        df = df[~mask_null]  # drop them

        # 3. invalid predicted target
        valid_values = df['Outcome'].unique()
        mask_invalid_pred = ~df[f'{self.enhancer_name}_pred'].isin(valid_values)
        removed_invalid = pd.DataFrame({
            ind: df[mask_invalid_pred][ind],
            "motivation": "invalid_predicted_target"
        })
        df = df[~mask_invalid_pred]  # drop them

        # 4. Concatenate all removed indices
        removed_all = pd.concat([removed_empty, removed_null, removed_invalid], ignore_index=True)

        # 5. Save them
        self.ch.save_dataframe(removed_all, f"{self.output_path}{self.enhancer_name}_removed_error_idx.csv")

        # Debug info
        self.lm.printl(f"Removed {len(removed_empty)} rows for empty_ranking_and_rules")
        self.lm.printl(f"Removed {len(removed_null)} rows for ranking_null")
        self.lm.printl(f"Removed {len(removed_invalid)} rows for invalid_predicted_target")

        return df

    # PUBLIC
    # ------------------------------------------------------------------------------------------------------------------
    @log_method
    def initialize_enhancer(self, intialize_model: bool = True):
        self.lm.printl(f"Initializing enhancer: {self.enhancer_name} with LLM: {self.llm_name} and RAG: {self.rag}")
        if self.enhancer_name == 'medrag':
            self.en_model = MedRagInterface(self.lm, self.ch, self.icm, self.dm, self.dataset_prefix, 
                                            self.enhancer_name, self.llm_name, self.rag, self.retriever_name, self.corpus_name, 
                                            self.rag_K_documents, self.return_options, self.output_path, 
                                            self.cuda_visible_devices, self.parallel)
            # Initialize MedRag model only if specified (to avoid re-initialization if it is not necessary). 
            # For instance if I want to run the clean_enhancer_df() method,
            # I must create the Enhancer object, but I do not need to initialize the MedRag model
            if intialize_model:
                self.en_model.initialize_medrag()
       
    
    @log_method
    def run_enhancer(self, df: Optional[pd.DataFrame] = None, filter_list_index: Optional[List[int]] = None):
        if df is not None:
            test_df = df
        else:
            test_df = self.__get_test_and_select_columns()
        if filter_list_index is None:
            self.to_update = True
        else:
            self.to_update = False

        # Filter rows to process, setting to_update flag in the model
        self.en_model.set_to_update(self.to_update)
        rows_to_process = self.__filter_rows_to_process(test_df, filter_list_index)
        
        if self.enhancer_name == 'medrag':
            self.en_model.run_medrag(rows_to_process)
   
    @log_method
    def clean_enhancer_df(self):
        try:
            df = self.ch.read_dataframe(f"{self.output_path}{self.enhancer_name}_df.csv", dtype=dtype)
        except Exception:
            try:
                self.lm.printl(f"Warning: {self.output_path} corrupted. Trying to read with on_bad_lines='skip'")
                df = self.ch.read_dataframe(f"{self.output_path}{self.enhancer_name}_df.csv", dtype=dtype, on_bad_lines="skip")
            except Exception as e:
                self.lm.printl(f"Failed to read enhancer dataframe: {e}")
                raise e

        enhancer_cleaned_df = self.__clean_df(df)
        self.ch.save_dataframe(enhancer_cleaned_df, f"{self.output_path}{self.enhancer_name}_cleaned_df.csv")
    

        # Compute classification report for the enhancer predictions (only test set)
        report_enhancer = classification_report(enhancer_cleaned_df[f"{self.info['target']}"], enhancer_cleaned_df[f"{self.enhancer_name}_pred"])
        self.ch.save_txt(str(report_enhancer), f"{self.output_path}{self.enhancer_name}_test.txt")
        return enhancer_cleaned_df

    