#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
from data_loader import RecipeRecommender

def main():
    """
    Тестирование работы рекомендательной системы на основе SASRec
    """
    # Определяем путь к данным и модели
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "processed_data")
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "logs/food_recommendations/checkpoint_True_42.ckpt")
    
    print(f"Загрузка данных из {data_path}...")
    print(f"Модель будет загружена из {model_path}")
    
    # Создаем рекомендательную систему
    try:
        recommender = RecipeRecommender(data_path, model_path)
        print(f"Data loaded successfully!")
        print(f"Maximum user ID: {recommender.max_user_id}")
        print(f"Maximum recipe ID: {recommender.max_item_id}")
        
        # Тестируем получение популярных рецептов
        print("\n=== Popular Recipes ===")
        popular_recipes = recommender.get_popular_recipes(5)
        for recipe_id in popular_recipes:
            print(f"- {recommender.get_recipe_name(recipe_id)}")
        
        # Тестируем получение рекомендаций для пользователя
        print("\n=== Recommendations for User ===")
        test_user_id = 1
        print(f"Recommendations for user #{test_user_id}:")
        recommendations = recommender.get_recommendations_for_user(test_user_id, 5)
        for recipe_id in recommendations:
            print(f"- {recommender.get_recipe_name(recipe_id)}")
        
        # Тестируем получение описания рецепта
        print("\n=== Recipe Description ===")
        test_recipe_id = popular_recipes[0]
        print(f"Description for {recommender.get_recipe_name(test_recipe_id)}:")
        print(recommender.get_recipe_description(test_recipe_id))
        
        # Тестируем получение похожих рецептов
        print("\n=== Similar Recipes ===")
        print(f"Recipes similar to {recommender.get_recipe_name(test_recipe_id)}:")
        similar_recipes = recommender.get_similar_recipes(test_recipe_id, 3)
        for recipe_id in similar_recipes:
            print(f"- {recommender.get_recipe_name(recipe_id)}")
        
    except Exception as e:
        print(f"Ошибка при загрузке данных: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main()) 