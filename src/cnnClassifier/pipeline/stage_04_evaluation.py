from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.evaluation import Evaluation
from cnnClassifier import logger




STAGE_NAME = "Evaluation stage"


class EvaluationPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Create configuration manager from config file(configuration.py)
        eval_config = config.get_evaluation_config() # Get evaluation configuration
        evaluation = Evaluation(eval_config) # Create evaluation component
        evaluation.evaluation() # Evaluate the model
        evaluation.save_score() # Save evaluation score
        evaluation.log_into_mlflow() # Log into MLflow
