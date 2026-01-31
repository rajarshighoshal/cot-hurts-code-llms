import re
from data_loader.base import BaseLoader


class HumanEvalPython(BaseLoader):
    def __init__(self):
        super().__init__()
        self.file_name = 'humanevalpython.jsonl'
        self.load_data()

    def get_prompts(self):
        return self.data['prompt'].tolist()