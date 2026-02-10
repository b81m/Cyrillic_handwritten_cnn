import json
from pathlib import Path
from typing import Dict, Any


class ModelStatSaver:
    """Class for saving model stats in JSON format with automatic directory management
    Create directory automatically.

    Directory structure:
        ./models_training_stats/
            base_model.json
            lenet5.json

    Example:
        saver = ModelStatSaver()
        saver(base_model.json, training_time)
    """
    def __init__(self,save_dir: str='./src/models_training_stats/'):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def __call__(self, json_data: Dict[str, Any],training_time,model_name='base_model',file_name='base_model.json'):
        if file_name.endswith('.json'):
            file_name = f'{self.save_dir}/{file_name}'
        else:
            file_name = f'{self.save_dir}/{file_name}.json'

        json_data['model_name'] = model_name
        json_data['training_time'] = training_time

        with open(file_name,'w') as f:
            json.dump(json_data, f,indent=4)

