import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os
from utils.checkpoint.checkpoint import *
from utils.integrity_constraint_manager.integrity_constraint_manager import IntegrityConstraintManager
from utils.log_manager.log_manager import *
from utils.decorator_definition import *
from typing import Optional
from utils.common_variables import *

absolute_path = os.path.dirname(__file__)
# file_name = os.path.splitext(os.path.basename(__file__))[0]
results_path = os.path.join(absolute_path, f"..{os.sep}results{os.sep}")
data_path = os.path.join(absolute_path, f"..{os.sep}data{os.sep}")

class Preprocessing:
    def __init__(self, ch: Checkpoint, lm: LogManager, dataset_prefix: str):
        self.ch: Checkpoint = ch
        self.lm: LogManager = lm
        self.icm: IntegrityConstraintManager = IntegrityConstraintManager(lm)
        self.icm.check_dataset(dataset_prefix)

        self.dataset_prefix: str = dataset_prefix
        self.dataset: str = f"{self.dataset_prefix}.csv"

        self.info: Dict[str, Union[str, List[str]]] = df_info[self.dataset_prefix]

    @staticmethod
    def __preprocessing_pima(df: pd.DataFrame) -> pd.DataFrame:
        df[['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']] = df[
            ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']].replace(0, np.NaN)

        df['Glucose'] = df['Glucose'].fillna(df['Glucose'].mean())
        df['BloodPressure'] = df['BloodPressure'].fillna(df['BloodPressure'].mean())
        df['SkinThickness'] = df['SkinThickness'].fillna(df['SkinThickness'].median())
        df['Insulin'] = df['Insulin'].fillna(df['Insulin'].median())
        df['BMI'] = df['BMI'].fillna(df['BMI'].median())
        df[ind] = df.index  # Adding an index column

        return df

    # PUBLIC
    # ------------------------------------------------------------------------------------------------------------------
    @log_method
    def preprocess_dataframe(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """

        :param df:
        :return:
        """
        if self.dataset_prefix == 'pima':
            if df is None:
                df: pd.DataFrame = self.ch.read_dataframe(f"{data_path}{self.dataset}", dtype=dtype)
            df = self.__preprocessing_pima(df)

        self.ch.save_dataframe(df, f"{data_path}{self.dataset_prefix}_preprocessed.csv")
        return df