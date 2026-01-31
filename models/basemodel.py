import yaml
from models.configs.config import Config


class BaseModel:
    def __init__(self, device, model_class):
        self.model_class = model_class
        self.device = device
        self.config = dict()
        self.load_config()

    def load_config(self):
        base_dir = 'models/configs/'
        file_name = base_dir + self.model_class + '.yaml'
        with open(file_name, 'r') as file:
            config_dict = yaml.safe_load(file)
            self.config = Config(config_dict=config_dict[self.model_class])

    def load_model(self):
        pass

