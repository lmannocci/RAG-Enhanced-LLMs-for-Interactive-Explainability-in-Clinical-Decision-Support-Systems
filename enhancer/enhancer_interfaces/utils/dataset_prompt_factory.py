from typing import Dict

from enhancer.enhancer_interfaces.dataset_prompt_builder.pima_prompt import PimaPrompt
from enhancer.enhancer_interfaces.utils.dataset_prompt import DatasetPrompt



class DatasetPromptFactory:

    _PROMPTS: Dict[str, type[DatasetPrompt]] = {
        "pima": PimaPrompt
    }

    @classmethod
    def create(cls, dataset_prefix: str) -> DatasetPrompt:
        try:
            return cls._PROMPTS[dataset_prefix]()
        except KeyError:
            raise ValueError(f"Unknown dataset prefix: {dataset_prefix}")
