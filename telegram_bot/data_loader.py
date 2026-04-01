#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import scipy.sparse as sp
import pandas as pd
import torch
from torch.utils.data import DataLoader

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from source.model import SASRec
# Remove imports of pytorch-lightning modules
# from source.modules import SeqRec
# from source.datasets import CausalLMPredictionDataset, PaddingCollateFn

from recipe_data import RecipeData

class RecipeRecommender:
    def __init__(self, data_path, model_path=None):
        """
        Инициализация рекомендательной системы на основе SASRec
        
        Args:
            data_path (str): Путь к директории с данными
            model_path (str): Путь к сохраненной модели (если есть)
        """
        self.data_path = data_path
        self.model_path = model_path
        
        # Загружаем данные - используем полный набор данных вместо разделения на train и validation
        self.full_data = pd.read_csv(os.path.join(data_path, "full_food_recommendations.csv"))
        
        # Добавляем 1 к item_id, так как в модели SASRec 0 используется для padding
        self.full_data['item_id'] += 1
        
        # Получаем максимальные значения для инициализации модели
        self.max_user_id = self.full_data['user_id'].max()
        self.max_item_id = self.full_data['item_id'].max()
        
        # Создаем словарь для хранения последовательностей взаимодействий пользователей
        self.user_sequences = self._create_user_sequences()
        
        # Создаем словарь для хранения популярности рецептов
        self.item_popularity = self._calculate_item_popularity()
        
        # Параметры модели
        self.model_config = {
            "maxlen": 128,
            "hidden_units": 64,
            "num_blocks": 2,
            "num_heads": 2,
            "dropout_rate": 0.1
        }
        
        # Инициализируем модель
        self.model = self._initialize_model()
        
        # Загружаем веса модели, если путь указан
        if self.model_path and os.path.exists(self.model_path):
            self._load_model_weights()
        
        # Загружаем данные о рецептах
        self.recipe_data = RecipeData()
    
    def _create_user_sequences(self):
        """
        Создает словарь последовательностей взаимодействий пользователей,
        отсортированных по времени
        
        Returns:
            dict: Словарь {user_id: [item_id1, item_id2, ...]}
        """
        # Используем полный набор данных
        all_data = self.full_data
        
        # Сортируем по пользователю и времени
        all_data = all_data.sort_values(['user_id', 'timestamp'])
        
        # Создаем словарь последовательностей
        user_sequences = {}
        for user_id, group in all_data.groupby('user_id'):
            user_sequences[user_id] = group['item_id'].tolist()
        
        return user_sequences
    
    def _calculate_item_popularity(self):
        """
        Calculate recipe popularity
        
        Returns:
            dict: Dictionary {item_id: popularity_score}
        """
        # Используем полный набор данных
        item_counts = self.full_data['item_id'].value_counts().to_dict()
        return item_counts
    
    def _initialize_model(self):
        """
        Инициализирует модель SASRec
        
        Returns:
            torch.nn.Module: Модель SASRec
        """
        model = SASRec(
            item_num=self.max_item_id,
            **self.model_config
        )
        return model
    
    def _load_model_weights(self):
        """
        Загружает веса модели из файла
        """
        try:
            checkpoint = torch.load(self.model_path, map_location=torch.device('cpu'))
            
            # Проверяем формат чекпоинта
            if 'state_dict' in checkpoint:
                # Если это чекпоинт PyTorch Lightning, извлекаем state_dict модели
                state_dict = {}
                for key, value in checkpoint['state_dict'].items():
                    # Удаляем префикс 'model.' из ключей, если он есть
                    if key.startswith('model.'):
                        state_dict[key[6:]] = value
                    else:
                        state_dict[key] = value
                
                # Проверяем размер эмбеддингов
                if 'item_emb.weight' in state_dict:
                    checkpoint_item_num = state_dict['item_emb.weight'].shape[0]
                    model_item_num = self.model.item_emb.weight.shape[0]
                    
                    if checkpoint_item_num != model_item_num:
                        print(f"Размер эмбеддингов в чекпоинте ({checkpoint_item_num}) не совпадает с размером модели ({model_item_num})")
                        print(f"Пересоздаем модель с правильным размером...")
                        
                        # Пересоздаем модель с правильным размером
                        self.model = SASRec(
                            item_num=checkpoint_item_num - 1,  # -1, так как в модели добавляется +1 для padding
                            **self.model_config
                        )
                
                # Загружаем веса в модель
                self.model.load_state_dict(state_dict, strict=False)
            else:
                # Если это обычный чекпоинт PyTorch
                # Проверяем размер эмбеддингов
                if 'item_emb.weight' in checkpoint:
                    checkpoint_item_num = checkpoint['item_emb.weight'].shape[0]
                    model_item_num = self.model.item_emb.weight.shape[0]
                    
                    if checkpoint_item_num != model_item_num:
                        print(f"Размер эмбеддингов в чекпоинте ({checkpoint_item_num}) не совпадает с размером модели ({model_item_num})")
                        print(f"Пересоздаем модель с правильным размером...")
                        
                        # Пересоздаем модель с правильным размером
                        self.model = SASRec(
                            item_num=checkpoint_item_num - 1,  # -1, так как в модели добавляется +1 для padding
                            **self.model_config
                        )
                
                self.model.load_state_dict(checkpoint, strict=False)
                
            print(f"Модель успешно загружена из {self.model_path}")
        except Exception as e:
            print(f"Ошибка при загрузке модели: {e}")
            # Продолжаем работу без предварительно обученной модели
            print("Продолжаем работу без предварительно обученной модели")
    
    def update_user_sequence(self, user_id, liked_recipes):
        """
        Обновляет последовательность взаимодействий пользователя на основе лайкнутых рецептов
        
        Args:
            user_id (int): ID пользователя в Telegram
            liked_recipes (list): Список ID лайкнутых рецептов
            
        Returns:
            bool: True, если последовательность была обновлена, False в противном случае
        """
        if not liked_recipes:
            return False
        
        # Создаем уникальный ID для пользователя Telegram
        telegram_user_id = 1000000 + user_id  # Добавляем большое число, чтобы избежать конфликтов с существующими ID
        
        # Добавляем 1 к ID рецептов, как это делается в конструкторе
        sequence = [recipe_id + 1 for recipe_id in liked_recipes]
        
        # Обновляем последовательность пользователя
        self.user_sequences[telegram_user_id] = sequence
        
        # Обновляем максимальный ID пользователя, если нужно
        self.max_user_id = max(self.max_user_id, telegram_user_id)
        
        print(f"Обновлена последовательность для пользователя Telegram {user_id} (внутренний ID: {telegram_user_id}): {sequence}")
        return True
    
    def get_recommendations_for_user(self, user_id, n=10, offset=0):
        """
        Получает рекомендации для пользователя на основе его истории взаимодействий
        
        Args:
            user_id (int): ID пользователя
            n (int): Количество рекомендаций
            offset (int): Смещение (для пагинации)
            
        Returns:
            list: Список ID рекомендованных рецептов
        """
        # Проверяем, является ли пользователь пользователем Telegram
        telegram_user_id = 1000000 + user_id
        if telegram_user_id in self.user_sequences:
            # Используем последовательность пользователя Telegram
            user_id = telegram_user_id
            print(f"Используем последовательность пользователя Telegram (внутренний ID: {user_id})")
        
        # Если пользователь новый (не из обучающего набора), возвращаем популярные рецепты
        if user_id not in self.user_sequences:
            print(f"User {user_id} not found in training set, using popular recipes")
            return self.get_popular_recipes(n, offset)
        
        # Получаем последовательность взаимодействий пользователя
        sequence = self.user_sequences[user_id]
        seen_items = torch.tensor(sequence)
        print(f"Sequence for user {user_id}: {sequence}")

        # Если последовательность пустая, возвращаем популярные рецепты
        if not sequence:
            print(f"Sequence for user {user_id} is empty, using popular recipes")
            return self.get_popular_recipes(n, offset)
        
        # Ограничиваем длину последовательности
        if len(sequence) > self.model_config["maxlen"]:
            sequence = sequence[-self.model_config["maxlen"]:]
        
        # Создаем входные данные для модели
        input_ids = torch.tensor([sequence]).long()
        attention_mask = torch.ones_like(input_ids).float()
        
        # Получаем предсказания модели
        self.model.eval()
        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask)
        
        # Получаем предсказания для последнего элемента последовательности
        last_item_idx = len(sequence) - 1
        preds = outputs[0, last_item_idx, :]
        
        # Фильтруем уже просмотренные рецепты
        k = min(self.max_item_id, preds.shape[0])
        scores, indices = torch.topk(preds, k=k)
        
        # Удаляем уже просмотренные рецепты
        mask = torch.isin(indices, seen_items, invert=True)
        filtered_indices = indices[mask]
        
        # Применяем смещение и лимит
        paginated_indices = filtered_indices[offset:offset+n]
        
        # Преобразуем в список и вычитаем 1 (так как в модели мы добавляли 1)
        recommendations = [idx.item() - 1 for idx in paginated_indices]
        
        return recommendations
    
    def get_popular_recipes(self, n=10, offset=0):
        """
        Получает самые популярные рецепты
        
        Args:
            n (int): Количество рецептов
            offset (int): Смещение (для пагинации)
            
        Returns:
            list: Список ID популярных рецептов
        """
        # Сортируем рецепты по популярности
        popular_items = sorted(self.item_popularity.items(), key=lambda x: x[1], reverse=True)
        
        # Применяем смещение и лимит
        paginated_items = popular_items[offset:offset+n]
        
        # Возвращаем ID рецептов (вычитаем 1, так как в модели мы добавляли 1)
        return [item_id - 1 for item_id, _ in paginated_items]
    
    def get_recipes_by_category(self, category_id, n=10, offset=0):
        """
        Получает рецепты определенной категории
        
        Args:
            category_id (int): ID категории (0 - закуски, 1 - основные блюда, 2 - десерты)
            n (int): Количество рецептов
            offset (int): Смещение (для пагинации)
            
        Returns:
            list: Список ID рецептов выбранной категории
        """
        # В данном случае у нас нет информации о категориях рецептов в датасете
        # Поэтому мы просто возвращаем популярные рецепты
        return self.get_popular_recipes(n, offset)
    
    def get_similar_recipes(self, recipe_id, n=5, offset=0):
        """
        Получает похожие рецепты на основе категории, ингредиентов и предпочтений пользователей
        
        Args:
            recipe_id (int): ID рецепта
            n (int): Количество похожих рецептов
            offset (int): Смещение (для пагинации)
            
        Returns:
            list: Список ID похожих рецептов
        """
        # Получаем информацию о рецепте
        recipe_info = self.recipe_data.get_recipe_info(recipe_id)
        
        # Создаем список кандидатов (все рецепты, кроме текущего)
        all_recipes = list(self.recipe_data.recipes.keys())
        candidates = [r for r in all_recipes if r != recipe_id]
        
        # Если нет кандидатов, возвращаем популярные рецепты
        if not candidates:
            return self.get_popular_recipes(n, offset)
        
        # Получаем категорию текущего рецепта
        current_category = recipe_info.get('category', '')
        
        # Получаем ингредиенты текущего рецепта
        current_description = recipe_info.get('description', '')
        current_ingredients = []
        if "Ингредиенты:" in current_description:
            ingredients_section = current_description.split("Ингредиенты:")[1].split("\n\n")[0]
            current_ingredients = [line.strip().replace("- ", "") for line in ingredients_section.split("\n") if line.strip()]
        
        # Рассчитываем схожесть для каждого кандидата
        similarity_scores = []
        
        for candidate_id in candidates:
            candidate_info = self.recipe_data.get_recipe_info(candidate_id)
            score = 0
            
            # Бонус за совпадение категории (вес: 2)
            if candidate_info.get('category', '') == current_category:
                score += 2
            
            # Бонус за общие ингредиенты
            candidate_description = candidate_info.get('description', '')
            candidate_ingredients = []
            if "Ингредиенты:" in candidate_description:
                ingredients_section = candidate_description.split("Ингредиенты:")[1].split("\n\n")[0]
                candidate_ingredients = [line.strip().replace("- ", "") for line in ingredients_section.split("\n") if line.strip()]
            
            # Считаем количество общих ингредиентов
            common_ingredients = 0
            for ingredient in current_ingredients:
                for c_ingredient in candidate_ingredients:
                    # Проверяем, содержит ли ингредиент кандидата текущий ингредиент или наоборот
                    if ingredient.lower() in c_ingredient.lower() or c_ingredient.lower() in ingredient.lower():
                        common_ingredients += 1
                        break
            
            # Бонус за общие ингредиенты (вес: 0.5 за каждый общий ингредиент)
            score += 0.5 * common_ingredients
            
            # Бонус за популярность (вес: 0.1 * log(популярность))
            popularity = self.item_popularity.get(candidate_id + 1, 0)
            if popularity > 0:
                import math
                score += 0.1 * math.log(popularity + 1)
            
            similarity_scores.append((candidate_id, score))
        
        # Сортируем кандидатов по убыванию схожести
        similarity_scores.sort(key=lambda x: x[1], reverse=True)
        
        # Применяем смещение и лимит
        paginated_scores = similarity_scores[offset:offset+n]
        
        # Возвращаем топ-N похожих рецептов
        similar_recipes = [recipe_id for recipe_id, _ in paginated_scores]
        
        return similar_recipes
    
    def get_recipe_name(self, recipe_id):
        """
        Получает название рецепта по его ID
        
        Args:
            recipe_id (int): ID рецепта
            
        Returns:
            str: Название рецепта
        """
        recipe_info = self.recipe_data.get_recipe_info(recipe_id)
        return recipe_info["name"]
    
    def get_recipe_description(self, recipe_id):
        """
        Получает описание рецепта по его ID
        
        Args:
            recipe_id (int): ID рецепта
            
        Returns:
            str: Описание рецепта
        """
        recipe_info = self.recipe_data.get_recipe_info(recipe_id)
        
        # Добавляем информацию о популярности
        popularity = self.item_popularity.get(recipe_id + 1, 0)
        description = f"Popularity: {popularity} interactions\n\n"
        description += recipe_info["description"]
        
        return description

# Пример использования
if __name__ == "__main__":
    # Путь к данным и модели
    data_path = "../processed_data"
    model_path = "../logs/food_recommendations/checkpoint_True_42.ckpt"
    
    # Создаем рекомендательную систему
    recommender = RecipeRecommender(data_path, model_path)
    
    # Получаем рекомендации для пользователя
    user_id = 0
    recommendations = recommender.get_recommendations_for_user(user_id, 5)
    
    print(f"Рекомендации для пользователя #{user_id}:")
    for i, recipe_id in enumerate(recommendations):
        print(f"{i+1}. {recommender.get_recipe_name(recipe_id)}") 