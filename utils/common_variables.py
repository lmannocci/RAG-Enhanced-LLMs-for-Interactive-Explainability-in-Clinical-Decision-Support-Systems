from typing import List, Tuple, Dict, Union

from scipy.signal import dfreqresp

dtype: Dict = {}
dpi = 300
ind = 'original_index'
level: Dict[str, int] = {
    'blackbox': 1,
    'explainer': 2,
    'enhancer': 3,
    'evaluator': 4,
    'selector': 5
}

av_datasets = ['pima']
av_models = ['random_forest']
av_explainers = ['lime']
av_models_explainer = {
    'random_forest': ['lime'],
}
models_to_be_scaled = []

av_enhancers = ['medrag']
av_enhancers_rag = {'medrag': [True]
                    }
llms_map = {
    'mixtral': 'mistralai/Mixtral-8x7B-Instruct-v0.1',
}
llm_map_inverse = {v: k for k, v in llms_map.items()}

av_llms = ['mixtral']
av_corpus = ['StatPearls']
av_retrievers = ['MedCPT']


av_selectors = ['simple']
av_metrics_exp_ranking = ['rbo']


av_metrics = ['cosine_similarity']

av_aggregation_methods = ['average']

df_info: Dict[str, Dict[str, Union[str, List[str]]]] = {
    'pima': {
        'columns': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
                    'DiabetesPedigreeFunction', 'Age', 'Outcome'],
        'x_columns': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
                      'DiabetesPedigreeFunction', 'Age'],
        'num_columns': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI',
                        'DiabetesPedigreeFunction', 'Age'],
        'cat_columns': [],
        'target': 'Outcome'
    }
}

# ABBREVIATIONS
abbreviations: Dict[str, str] = {
    'blackbox': 'bb',
    'explainer': 'ex',
    'enhancer': 'en',
    'decision_system': 'ds',
    'random_forest': 'rf',
    'medrag': 'md'
}