import pandas as pd
import sys
import os


from blackblox.blackbox import Blackbox
from enhancer.enhancer import Enhancer
from explainer.explainer import Explainer
from utils.checkpoint.checkpoint import *
from input_config_pima import *

from utils.common_variables import *
from preprocessing.preprocessing import Preprocessing
from selector.selector import Selector
from evaluator.evaluator import Evaluator

absolute_path = os.path.dirname(__file__)
results = os.path.join(absolute_path, f"results{os.sep}")
data_path = os.path.join(absolute_path, f"data{os.sep}")

# GPU AND PARALLEL SETTINGS
cuda_visible_devices = "0,1,2,3,4,5"
parallel = True

# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    lm: LogManager = LogManager('main')
    ch: Checkpoint = Checkpoint()

    env_name = os.path.basename(sys.prefix)
    lm.printl(f"Environment: {env_name}")
    lm.printl(f"Using dataset: {dataset_prefix}")

    pr: Preprocessing = Preprocessing(ch, lm, dataset_prefix)
    df: pd.DataFrame = pr.preprocess_dataframe()

    dataset = f"{dataset_prefix}_preprocessed.csv"
    df: pd.DataFrame = ch.read_dataframe(f"{data_path}{dataset}", dtype=dtype)

    bb: Blackbox = Blackbox(ch, lm, dataset_prefix, model_name, model_prefix, param_grid[model_name])
    bb.construct_bb(compute_model=True)


    lm.printl(f"Explaining model: {model_name} with explainer: {explainer_name}")
    ex = Explainer(ch, lm, dataset_prefix, model_name, model_prefix, explainer_name)
    ex.explain() # Adjust the number of rows to sample as needed n_row_sampling=10000

    en: Enhancer = Enhancer(ch, lm, dataset_prefix, enhancer_name, llm_name=llm_name, rag=rag, return_options=return_options, 
                            rag_K_documents=rag_K_documents, cuda_visible_devices=cuda_visible_devices, parallel=parallel)
    en.initialize_enhancer()
    en.run_enhancer()  # Run on the entire dataset


    # CLEAN ENHANCER DATAFRAME ONLY
    en: Enhancer = Enhancer(ch, lm, dataset_prefix, enhancer_name, llm_name=llm_name, rag=rag, return_options=return_options,  rag_K_documents=rag_K_documents)
    en.initialize_enhancer(intialize_model=False)
    en.clean_enhancer_df()


    ev: Evaluator = Evaluator(ch, lm, dataset_prefix, model_name, model_prefix, explainer_name, enhancer_name,  llm_name, rag, top_k, metric_exp_ranking)
    ev.compute_evaluation()
    ev.compute_breakdown_agreement()

    se: Selector = Selector(ch, lm, dataset_prefix, model_name, model_prefix, explainer_name, enhancer_name,  llm_name, rag, selector_name, top_k, metric_exp_ranking)
    se.apply_selector()