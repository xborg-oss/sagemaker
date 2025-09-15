"""Evaluation script for measuring mean squared error."""

import subprocess
import sys
import json
import logging
import pathlib
import tarfile
import os

import numpy as np
import pandas as pd


logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(logging.StreamHandler())

if __name__ == "__main__":
    try:
        logger.info("Starting evaluation.")
        model_path = "/opt/ml/processing/model/model.tar.gz"
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
            
        with tarfile.open(model_path) as tar:
            tar.extractall(path="./hf_model")

        logger.info(f"Model files extracted: {os.listdir('./hf_model')}")

        eval_json_path = "./hf_model/evaluation.json"
        if not os.path.exists(eval_json_path):
            raise FileNotFoundError(f"Evaluation file not found: {eval_json_path}")
            
        with open(eval_json_path) as f:
            eval_result = json.load(f)

        logger.info(f"Evaluation results: {eval_result}")
        output_dir = "/opt/ml/processing/evaluation"
        pathlib.Path(output_dir).mkdir(parents=True, exist_ok=True)

        evaluation_path = f"{output_dir}/evaluation.json"
        with open(evaluation_path, "w") as f:
            f.write(json.dumps(eval_result))
            
        logger.info(f"Evaluation results written to: {evaluation_path}")
        
    except (FileNotFoundError, tarfile.TarError, json.JSONDecodeError) as e:
        logger.error(f"Evaluation failed: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during evaluation: {e}")
        raise
