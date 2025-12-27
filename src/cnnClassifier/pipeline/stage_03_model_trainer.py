from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.model_trainer import Training
from cnnClassifier import logger




STAGE_NAME = "Training"



class ModelTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Create configuration manager from config file(configuration.py)
        training_config = config.get_training_config() # Get training configuration
        training = Training(config=training_config) # Create training component
        training.get_base_model() # Get the base model
        training.train_valid_generator() # Create train and valid data generators
        training.train() # Train the model

