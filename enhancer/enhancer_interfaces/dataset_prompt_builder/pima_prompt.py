import re
import pandas as pd
from typing import Union
import json
from enhancer.enhancer_interfaces.utils.dataset_prompt import DatasetPrompt

class PimaPrompt(DatasetPrompt):
    # Dataset-specific constants (no options version)
    CONDITION_NAME = "diabetes"
    POSITIVE_LABEL = "has diabetes"
    NEGATIVE_LABEL = "does not have diabetes"

    # Method to create a textual description of each patient
    def build_patient_description(self, row: pd.Series):
        description = (f"The patient has Age: {row['Age']} ('Age'), "
                       f"has had Pregnancies: {row['Pregnancies']} ('Pregnancies'), "
                       f"has Glucose: {row['Glucose']} ('Glucose'), "
                       f"has BloodPressure: {row['BloodPressure']} ('BloodPressure'), "
                       f"has SkinThickness: {row['SkinThickness']} ('SkinThickness'), "
                       f"has Insulin: {row['Insulin']} ('Insulin'), "
                       f"has BMI: {row['BMI']} ('BMI'), "
                       f"has DiabetesPedigreeFunction: {row['DiabetesPedigreeFunction']} ('DiabetesPedigreeFunction').")
        return description

