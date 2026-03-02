
dataset_prefix = 'pima'

model_name = 'random_forest'
model_prefix = 'balanced'


param_grid = {
    'random_forest': {
        # 'n_estimators': [100, 200],
        # 'max_depth': [10, 20],
        # 'min_samples_split': [2, 5],
        # 'min_samples_leaf': [2, 4],
        # 'max_features': ['sqrt'],
        # 'bootstrap': [True],
        # 'criterion': ['gini'],
        # 'class_weight': [None, 'balanced']
        'n_estimators': [200],
        'max_depth': [20],
        'min_samples_split': [5],
        'min_samples_leaf': [2],
        'max_features': ['sqrt'],
        'bootstrap': [True],
        'criterion': ['gini'],
        'class_weight': [None]
    }
}

explainer_name = 'lime'


enhancer_name = 'medrag'
llm_name = "mixtral"
rag = True # If True, use RAG approach; if False, use standard LLM enhancement
retriever_name="MedCPT"
corpus_name="StatPearls"
return_options = True
rag_K_documents = 10

top_k = 3
metric_exp_ranking = 'rbo'
selector_name = 'simple'