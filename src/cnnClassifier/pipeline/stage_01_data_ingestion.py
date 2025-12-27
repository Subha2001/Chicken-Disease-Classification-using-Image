from cnnClassifier.config.configuration import ConfigurationManager
from cnnClassifier.components.data_ingestion import DataIngestion
from cnnClassifier import logger


STAGE_NAME = "Data Ingestion stage"

class DataIngestionTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Create configuration manager from config file(configuration.py)
        data_ingestion_config = config.get_data_ingestion_config() # Get data ingestion configuration
        data_ingestion = DataIngestion(config=data_ingestion_config) # Create data ingestion component
        data_ingestion.download_file() # Download the file from source URL
        data_ingestion.extract_zip_file() # Extract the downloaded zip file
