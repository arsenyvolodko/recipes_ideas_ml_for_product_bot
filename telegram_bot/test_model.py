#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from data_loader import RecipeRecommender

def main():
    """
    Testing the SASRec model without pytorch-lightning
    """
    # Path to data and model
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "processed_data")
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "logs/food_recommendations/checkpoint_True_42.ckpt")
    
    print(f"Loading data from {data_path}...")
    print(f"Loading model from {model_path}")
    
    try:
        # Create recommendation system
        recommender = RecipeRecommender(data_path, model_path)
        
        # Get recommendations for a user
        user_id = 0
        print(f"\nGetting recommendations for user #{user_id}...")
        recommendations = recommender.get_recommendations_for_user(user_id, 5)
        
        print(f"\nRecommendations for user #{user_id}:")
        for i, recipe_id in enumerate(recommendations):
            print(f"{i+1}. {recommender.get_recipe_name(recipe_id)}")
        
        # Get popular recipes
        print(f"\nPopular recipes:")
        popular_recipes = recommender.get_popular_recipes(5)
        for i, recipe_id in enumerate(popular_recipes):
            print(f"{i+1}. {recommender.get_recipe_name(recipe_id)}")
        
        print("\nTesting completed successfully!")
        return 0
    except Exception as e:
        print(f"Error during testing: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main()) 