import numpy as np
import pandas as pd
import os
from typing import List, Tuple, Dict, Union, Optional
import matplotlib.pyplot as plt
import ast
import shap
import dalex as dx

from sklearn.model_selection import train_test_split
from utils.checkpoint.checkpoint import *
from utils.directory_manager.directory_manager import DirectoryManager
from utils.log_manager.log_manager import *
from utils.decorator_definition import *
from utils.common_variables import *
from utils.integrity_constraint_manager.integrity_constraint_manager import IntegrityConstraintManager

import lime
import lime.lime_tabular
from lime.lime_tabular import LimeTabularExplainer

absolute_path = os.path.dirname(__file__)
# file_name = os.path.splitext(os.path.basename(__file__))[0]
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")
data_path = os.path.join(absolute_path, f"..{os.sep}data{os.sep}")


class Explainer:
    def __init__(self, ch: Checkpoint, lm: LogManager, dataset_prefix: str, 
                 model_name: str, model_prefix: str,
                 explainer_name: str):
        self.en_model = None
        self.ch: Checkpoint = ch
        self.lm: LogManager = lm

        self.icm: IntegrityConstraintManager = IntegrityConstraintManager(lm)
        self.icm.check_dataset(dataset_prefix)
        self.icm.check_model(model_name)
        self.icm.check_explainer(explainer_name)
        self.icm.check_model_explainer(model_name, explainer_name)

        self.dm: DirectoryManager = DirectoryManager(lm, results_path, dataset_prefix, model_name=model_name, model_prefix=model_prefix, explainer_name=explainer_name)

        self.dataset_prefix: str = dataset_prefix
        self.dataset: str = f"{self.dataset_prefix}_preprocessed.csv"
        self.info: Dict[str, Union[str, List[str]]] = df_info[self.dataset_prefix]

        self.model_name: str = model_name
        self.model_prefix: str = model_prefix

        self.explainer_name: str = explainer_name

        if self.model_name in models_to_be_scaled:
            self.scaler = self.ch.load_model(self.dm.model_path + f"standard_scaler.joblib")
        self.model = self.ch.load_model(f"{self.dm.model_path}{self.model_name}_{self.model_prefix}.joblib")


        self.lm.printl(f"Running model: {self.model_name} with prefix: {self.model_prefix} and explainer: {self.explainer_name}")

    # START OF UTILITY METHODS
    # ------------------------------------------------------------------------------------------------------------------

    def __lime_predict_wrapper(self, unscaled_input):
        # Step 1: Recreate DataFrame with proper column names
        df = pd.DataFrame(unscaled_input, columns=self.info['x_columns'])

        if self.model_name in models_to_be_scaled:
            # Step 2: Apply the same scaler only to numerical columns
            scaled_numeric = pd.DataFrame(
                self.scaler.transform(df[self.info['num_columns']]),
                columns=self.info['num_columns'],
                index=df.index
            )

            # Step 3: Keep categorical columns as-is
            df_cat = df[self.info['cat_columns']]

            # Step 4: Recombine and ensure correct column order
            df_processed = pd.concat([scaled_numeric, df_cat], axis=1)
        else:
            # If no scaling is needed, just use the original DataFrame
            df_processed = df

        # Step 5: Predict
        return self.model.predict_proba(df_processed)

    @log_method
    def __save_lime_plot(self, exp_list, filename):
        # Extract feature importances
        features, importances = zip(*exp_list)
        
        pos_color="#4daf4a"
        neg_color="#e41a1c"
        # Assign colors: green for positive, red for negative
        colors = [pos_color if val >= 0 else neg_color for val in importances]
        
        # Plot
        plt.figure(figsize=(9, 3))
        bars = plt.barh(features, importances, color=colors, height=0.4)
        plt.xlabel('')
        # Increase x-tick label size
        plt.xticks(fontsize=12)
        
    #     plt.title('Local explanation for class Diabetes')
        
        # Compute x-axis limits
        max_val = max(abs(val) for val in importances)
        x_buffer = max_val * 0.2
        plt.xlim(-max_val - x_buffer, max_val + x_buffer)

        # Add value labels with proper alignment
        for bar, value in zip(bars, importances):
            width = bar.get_width()
            bar_center = bar.get_y() + bar.get_height() / 2
            label = f'{value:.3f}'

            if width >= 0:
                xpos = width + (0.01 * max_val)
                ha = 'left'
            else:
                xpos = width - (0.01 * max_val)
                ha = 'right'

            # In case of very large values, avoid sticking to the edge
            xpos = max(xpos, -max_val - x_buffer + 0.01) if width < 0 else min(xpos, max_val + x_buffer - 0.01)

            plt.text(xpos, bar_center, label, va='center', ha=ha, fontsize=12)
            
            
        # Set the background color to white
    #     plt.gca().set_facecolor('white')

    #     # Customize grid lines to be gray
    #     plt.grid(True, color='gray', linestyle='-', linewidth=0.5)
        plt.tight_layout()
        plt.savefig(filename, dpi=dpi)
        plt.close()

    # END OF UTILITY METHODS
    # ------------------------------------------------------------------------------------------------------------------


    # START EXPLAINER METHODS
    # ------------------------------------------------------------------------------------------------------------------

    @log_method
    def __lime_explainer(self, train_df: pd.DataFrame, test_df: pd.DataFrame, X_train: pd.DataFrame, X_test: pd.DataFrame):
        explainer = LimeTabularExplainer(X_train.values, feature_names=self.info['x_columns'], 
                                         discretize_continuous=True, class_names=['No Diabetes', 'Diabetes'], 
                                         mode='classification')

        explanations_list = []
        exp_object_dict = {}

        for i, row in test_df.iterrows():
            # X_test already contains the x_columns, but we need also the information about the original index and the prediction to include in the final DataFrame
            # so I will use the row from test_df, which contains all the necessary information
            row_x = row[self.info['x_columns']].values
            explanation = explainer.explain_instance(row_x,
                                                     self.__lime_predict_wrapper,
                                                     num_features=len(self.info['x_columns']), 
                                                     top_labels=1)
            # Get the correct label index for the explained class
            label_index = explanation.top_labels[0]
            # Get explanations for that class
            exp_data = list(dict(explanation.as_list(label=label_index)).keys())

            exp_dict = {}
            exp_dict[ind] = row[ind]  # index of the test set
            exp_dict[self.info['target']] = row[self.info['target']]  # target value
            exp_dict[self.model_name + '_pred'] = row[self.model_name + '_pred']  # prediction of the bb
            exp_dict[self.model_name + '_conf'] = row[self.model_name + '_conf']  # confidence of the bb
            for j, value in enumerate(exp_data):
                exp_dict[f'{self.explainer_name}_feature_{j}'] = value  # lime feature interval
            # exp_dict[self.explainer_name + '_exp'] = explanation  # lime explanation object (it is useless this line of code, as it saves the object as a string in the dataframe)
            exp_object_dict[row[ind]] = explanation # lime explanation object, must be saved in a dictionary as object
            exp_dict[self.explainer_name + '_exp_list'] = explanation.as_list(label=label_index)  # lime explanation list
            explanations_list.append(exp_dict)

            self.lm.printK(i, self.K, f"Explained instance {str(i + 1)}/{len(test_df)}")

        explanations_df = pd.DataFrame(explanations_list)

        self.ch.save_dataframe(explanations_df, f"{self.dm.explainer_path}{self.explainer_name}_df.csv")
        self.ch.save_object(exp_object_dict, f"{self.dm.explainer_path}{self.explainer_name}_exp_object_dict.pkl")


    # END EXPLAINER METHODS
    # ------------------------------------------------------------------------------------------------------------------

    # START METHODS FOR DATA AND MODEL
    # ------------------------------------------------------------------------------------------------------------------

    def __merge_test_set_with_predictions(self):
        # Read original full dataset and predicted test set
        df_original = self.ch.read_dataframe(f"{data_path}{self.dataset}", dtype=dtype)
        df_predicted = self.ch.read_dataframe(f"{self.dm.model_path}{self.model_name}_predicted.csv", dtype=dtype)

        # Define column names
        # target_col = self.info['target'] # target column is already in df_original
        pred_col = f"{self.model_name}_pred"
        conf_col = f"{self.model_name}_conf"
        required_columns = [ind, pred_col, conf_col]

        # Load saved train/test split indices
        train_idx = self.ch.read_dataframe(f"{self.dm.dataset_path}train_idx.csv", dtype=dtype)[ind]
        test_idx = self.ch.read_dataframe(f"{self.dm.dataset_path}test_idx.csv", dtype=dtype)[ind]

         # Extract test_df and train_df from original data
        test_df = df_original[df_original[ind].isin(test_idx)].copy()
        train_df = df_original[df_original[ind].isin(train_idx)].copy()

        test_df_merged = pd.merge(df_predicted[required_columns], test_df, on=ind, how='left')
        
        return train_df, test_df_merged
    
    def __sampling_test_set(self, test_df: pd.DataFrame, n_row_sampling: int) -> Tuple[pd.Series, pd.Series]:
        """
        Sample a subset of the test set for explanation.
        """
        if n_row_sampling >= len(test_df):
            self.lm.printl(f"Requested sampling size {n_row_sampling} is larger than the test set size {len(test_df)}. Using the entire test set.")
            raise ValueError("Sampling size is larger than the test set size.")
        
        sampled_idx_path = f"{self.dm.dataset_path}sampled_test_idx.csv"
        not_sampled_idx_path = f"{self.dm.dataset_path}not_sampled_test_idx.csv"
        
        if os.path.exists(sampled_idx_path) and os.path.exists(not_sampled_idx_path):
            sampled_test_idx = self.ch.read_dataframe(sampled_idx_path, dtype=dtype)[ind]
            not_sampled_test_idx = self.ch.read_dataframe(not_sampled_idx_path, dtype=dtype)[ind]
            self.lm.printl(f"Using pre-saved sampled test indices")
        else:
            self.lm.printl(f"Sampling {n_row_sampling} rows from the test set for {self.dataset_prefix} dataset")
            not_sampled_test_idx, sampled_test_idx = train_test_split(test_df[ind], test_size=n_row_sampling, stratify=test_df[self.info['target']], random_state=42)
            
            # Save indices as small dataframes
            self.ch.save_dataframe(pd.DataFrame({ind: sampled_test_idx}), sampled_idx_path)
            self.ch.save_dataframe(pd.DataFrame({ind: not_sampled_test_idx}), not_sampled_idx_path)
        
        # Filter test_df to only include sampled indices
        test_df = test_df[test_df[ind].isin(sampled_test_idx)].copy()
        self.lm.printl(f"Test set target distribution after sampling:\n{test_df[self.info['target']].value_counts()}")
        return test_df, sampled_test_idx, not_sampled_test_idx

    @log_method
    def __get_data_model(self, n_row_sampling: Optional[int] = 10000) -> Tuple[pd.DataFrame, pd.DataFrame]:

        train_df, test_df = self.__merge_test_set_with_predictions()

        if self.dataset_prefix == 'diabetes':
            test_df, sampled_test_idx, not_sampled_test_idx = self.__sampling_test_set(test_df, n_row_sampling)
        
        train_df = train_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        # Separate features and target
        # train_df e test_df already have 'index', target, model predictions and confidence, while X_train and X_test do not have these columns
        X_train = train_df[self.info['x_columns']]
        y_train = train_df[self.info['target']]
        X_test = test_df[self.info['x_columns']]
        y_test = test_df[self.info['target']]
        
        return train_df, test_df, X_train, X_test, y_train, y_test

    # END METHODS FOR DATA AND MODEL
    # ------------------------------------------------------------------------------------------------------------------

    # PUBLIC
    # ------------------------------------------------------------------------------------------------------------------
    @log_method
    def explain(self, n_row_sampling: Optional[int] = 10000):
        train_df, test_df, X_train, X_test, y_train, y_test = self.__get_data_model(n_row_sampling)
        self.K = int(0.1* len(test_df))  # K is the number of instances to explain, set to 10% of the test set size
        if self.explainer_name == 'lime':
            self.__lime_explainer(train_df, test_df, X_train, X_test)
        
            
    
    @log_method
    def lime_plot(self, index: int):
        explainer_df = self.ch.read_dataframe(f"{self.dm.explainer_path}{self.explainer_name}_df.csv", dtype=dtype)
        
        exp_list = ast.literal_eval(explainer_df[explainer_df['index']==index]['lime_exp_list'].values[0])
        self.__save_lime_plot(exp_list, f"lime_explanation_{str(index)}.png")