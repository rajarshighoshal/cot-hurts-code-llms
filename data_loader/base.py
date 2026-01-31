import os
import pandas as pd


class BaseLoader:
    def __init__(self):
        self.data_base_dir = "dataset/"
        self.file_name = None
        self.data = None

    def get_dataset_file(self):
        return os.path.join(self.data_base_dir, self.file_name)

    def load_data(self):
        file_path = self.get_dataset_file()
        self.data = pd.read_json(file_path, lines=True)
