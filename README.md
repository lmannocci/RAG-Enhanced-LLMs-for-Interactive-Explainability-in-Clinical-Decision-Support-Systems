# RAG-Enhanced LLMs for Interactive Explainability in Clinical Decision Support Systems

This repository contains the full pipeline and configuration files used to run the analysis on one dataset: **PIMA**.

---

## Repository Structure

```
.
├── input_config_pima.py   # Configuration parameters for the PIMA dataset
├── main.py                    # Main script to run the pipeline
└── (other modules/files used by the pipeline)
```

---

## Datasets

In this study, we use one dataset:

### **PIMA dataset**

The **PIMA dataset is publicly available for research purposes**:
[https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database]([https://doi.org/10.5281/zenodo.4647893](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)

---

## Configuration Files

### **input_config_pima.py**

Contains parameter settings required to run the analysis on the **PIMA** dataset, including:

* Dataset info
* Preprocessing options
* Model or algorithm parameters

## Main Execution Scripts

### **main.py**

Loads the configuration from `input_config_pima.py` and executes the full processing and analysis pipeline for the IO Russia dataset.

Run via:

```bash
python main_IORussia.py
```

---

## How to Use

1. **Install all dependencies** listed in your environment or requirements file.
2. **Configure parameters** in the relevant `input_config_*.py` file.
3. **Run the main script**.
4. Outputs will be stored in `./results/` directory and log will be saved in `./utils/LogManager/log/`

---

## Notes

* You may duplicate and adapt the current structure to support additional datasets.

---
