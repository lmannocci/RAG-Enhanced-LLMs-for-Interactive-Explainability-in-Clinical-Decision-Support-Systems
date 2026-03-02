from utils.common_variables import *
from utils.log_manager.log_manager import *
from utils.decorator_definition import *

from typing import List, Tuple, Dict, Union, Optional


class DirectoryManager:
    def __init__(self, lm: LogManager, results_path: str, dataset_prefix: str,
                 model_name: Optional[str] = None, model_prefix: Optional[str] = None,
                 explainer_name: Optional[str] = None,
                 enhancer_name: Optional[str] = None, llm_name: Optional[str] = None, rag: Optional[bool] = None,
                 retriever_name: Optional[str] = None, corpus_name: Optional[str] = None) -> None:  
        self.lm = lm
        self.results_path: str = results_path
        self.dataset_prefix: str = dataset_prefix
        self.model_prefix: str = model_prefix
        self.model_name: str = model_name
        self.explainer_name: str = explainer_name

        self.enhancer_name: str = enhancer_name
        self.llm_name: str = llm_name
        self.rag: bool = rag
        self.retriever_name: str = retriever_name
        self.corpus_name: str = corpus_name


        self.caller_filename = self._get_caller_filename()
        self.dataset_prefix: str = dataset_prefix
        self.dataset_path = f"{self.results_path}{self.dataset_prefix}{os.sep}"
        self.__create_directory(self.dataset_path)
        
        
        if level[self.caller_filename] == 1:
            self.__blackbox_directories()
        elif level[self.caller_filename] == 2:
            self.__explainer_directories()
        elif level[self.caller_filename] == 3:
            self.__enhancer_directories()
        elif level[self.caller_filename] == 4:
            self.__evaluator_directories()
        elif level[self.caller_filename] == 5:
            self.__selector_directories()


    def _get_caller_filename(self):
        """Returns the filename (without .py) of the script that instantiated this class."""
        stack = inspect.stack()
        caller_frame = stack[2]  # The instantiation happens at stack[2]
        caller_filename = os.path.splitext(os.path.basename(caller_frame.filename))[0]  # Remove .py extension
        return caller_filename

    def __create_directory(self, path):
        if not os.path.exists(path):
            os.mkdir(path)
            os.chmod(path, 0o777)
            self.lm.printl(f"Created directory {path}")

    def __blackbox_directories(self):
        self.model_path = f"{self.dataset_path}{self.model_name}_{self.model_prefix}{os.sep}"
        self.__create_directory(self.model_path)

    def __explainer_directories(self):
        self.__blackbox_directories()
        self.explainer_path = f"{self.model_path}{self.explainer_name}{os.sep}"
        self.__create_directory(self.explainer_path)

    def __enhancer_directories(self):
        # self.__blackbox_directories()
        self.enhancer_path = f"{self.dataset_path}{self.enhancer_name}_{self.llm_name}_{str(self.rag)}_{self.retriever_name}_{self.corpus_name}{os.sep}"
        self.__create_directory(self.enhancer_path)

        self.temp_answer_path = f"{self.enhancer_path}temp_answer_path{os.sep}"
        self.__create_directory(self.temp_answer_path)

    def __evaluator_directories(self):
        # Actually these 3 lines are not needed to create the directories, as they likely already exist, but just to access them with the variables
        self.__blackbox_directories()
        self.__explainer_directories()
        self.__enhancer_directories()

        self.evaluator_path = f"{self.dataset_path}evaluator{os.sep}"
        self.__create_directory(self.evaluator_path)


        self.ev_enhancer_path = f"{self.evaluator_path}{self.enhancer_name}_{self.llm_name}_{str(self.rag)}_{self.retriever_name}_{self.corpus_name}{os.sep}"
        self.__create_directory(self.ev_enhancer_path)
        self.ev_csv_path = f"{self.ev_enhancer_path}csv{os.sep}"
        self.__create_directory(self.ev_csv_path)

        self.ev_analysis_path = f"{self.ev_enhancer_path}analysis{os.sep}"
        self.__create_directory(self.ev_analysis_path)
        
        self.ev_analysis_agreement_path = f"{self.ev_analysis_path}agreement{os.sep}"
        self.__create_directory(self.ev_analysis_agreement_path)
        self.ev_analysis_confidence_path = f"{self.ev_analysis_path}confidence{os.sep}"
        self.__create_directory(self.ev_analysis_confidence_path)

        self.ev_analysis_report_path = f"{self.ev_analysis_path}report{os.sep}"
        self.__create_directory(self.ev_analysis_report_path)


    def __selector_directories(self):
        # Actually these 4 lines are not needed to create the directories, as they likely already exist, but just to access them with the variables
        self.__evaluator_directories()
        self.selector_path = f"{self.dataset_path}selector{os.sep}"
        self.__create_directory(self.selector_path)

        self.se_enhancer_path = f"{self.selector_path}{self.enhancer_name}_{self.llm_name}_{str(self.rag)}_{self.retriever_name}_{self.corpus_name}{os.sep}"
        self.__create_directory(self.se_enhancer_path)

        self.se_csv_path = f"{self.se_enhancer_path}csv{os.sep}"
        self.__create_directory(self.se_csv_path)
