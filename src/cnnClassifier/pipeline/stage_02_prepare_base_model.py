from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.prepare_base_model import PrepareBaseModel
from cnnClassifier import logger


STAGE_NAME = "Prepare base model"

class PrepareBaseModelTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Create configuration manager from config file(configuration.py)
        prepare_base_model_config = config.get_prepare_base_model_config() # Get prepare base model configuration
        prepare_base_model = PrepareBaseModel(config=prepare_base_model_config) # Create prepare base model component
        prepare_base_model.get_base_model() # Get the base model
        prepare_base_model.update_base_model() # Update the base model

