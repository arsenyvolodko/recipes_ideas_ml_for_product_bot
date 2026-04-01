#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys

def check_data_files():
    """
    Check for the necessary data files and model.
    Display a message if files are missing.
    """
    # Paths to necessary files
    # Check if we're running in Docker
    if os.path.exists('/.dockerenv'):
        # Paths inside Docker container
        data_path = "/app/processed_data"
        model_path = "/app/logs/food_recommendations/checkpoint_True_42.ckpt"
    else:
        # Paths for local run
        data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "processed_data")
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                                "logs/food_recommendations/checkpoint_True_42.ckpt")
    
    # Check if data directory exists
    if not os.path.exists(data_path):
        print(f"ERROR: Data directory not found: {data_path}")
        print("Create the processed_data directory and place the data files in it.")
        return False
    
    # Check for data files
    required_files = [
        "train_food_recommendations.csv",
        "validation_food_recommendations.csv",
        "test_food_recommendations.csv"
    ]
    
    missing_files = []
    for file in required_files:
        file_path = os.path.join(data_path, file)
        if not os.path.exists(file_path):
            missing_files.append(file)
    
    if missing_files:
        print(f"ERROR: The following data files were not found in {data_path}:")
        for file in missing_files:
            print(f"  - {file}")
        print("\nRun the data processing script to create these files:")
        print("python ../scripts/split_data.py")
        return False
    
    # Check if model directory exists
    model_dir = os.path.dirname(model_path)
    if not os.path.exists(model_dir):
        print(f"WARNING: Model directory not found: {model_dir}")
        print("Popularity-based recommendation will be used.")
        return True
    
    # Check if model file exists
    if not os.path.exists(model_path):
        print(f"WARNING: Model file not found: {model_path}")
        print("Popularity-based recommendation will be used.")
        return True
    
    print("All necessary data files and models found.")
    return True

if __name__ == "__main__":
    success = check_data_files()
    sys.exit(0 if success else 1) 