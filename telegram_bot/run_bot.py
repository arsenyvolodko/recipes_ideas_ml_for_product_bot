#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from bot import RecipeRecommenderBot
from check_data import check_data_files

def main():
    """
    Launch the bot with a test token
    """
    # Check for required data files
    print("Checking for required data files...")
    check_data_files()
    
    # Get token from environment variable or use test token
    token = os.environ.get("TELEGRAM_TOKEN", "YOUR_TELEGRAM_TOKEN")
    
    if token == "YOUR_TELEGRAM_TOKEN":
        print("WARNING: You are using a test token. For the bot to work, you need to specify a real token.")
        print("Set the TELEGRAM_TOKEN environment variable with your token.")
        print("For example: export TELEGRAM_TOKEN='your_token'")
        
        # Check if the user wants to continue with the test token
        response = input("Do you want to continue with the test token? (y/n): ")
        if response.lower() != 'y':
            print("Exiting.")
            return 1
    
    # Determine paths based on environment (Docker or local)
    if os.path.exists('/.dockerenv'):
        # Paths inside Docker container
        data_path = "/app/processed_data"
        model_path = "/app/logs/food_recommendations/checkpoint_True_42.ckpt"
    else:
        # Paths for local run
        data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "processed_data")
        model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "logs/food_recommendations/checkpoint_True_42.ckpt")
    
    print(f"Starting the bot using data from {data_path}...")
    if os.path.exists(model_path):
        print(f"Model will be loaded from {model_path}")
    else:
        print("Model not found. Popularity-based recommendation will be used.")
    
    try:
        # Create and start the bot
        bot = RecipeRecommenderBot(token, data_path, model_path if os.path.exists(model_path) else None)
        print("Bot started. Press Ctrl+C to exit.")
        bot.run()
    except Exception as e:
        print(f"Error starting the bot: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main()) 