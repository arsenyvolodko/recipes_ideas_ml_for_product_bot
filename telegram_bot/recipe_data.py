#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Модуль для работы с данными о рецептах
"""

import os
import pandas as pd
import csv
import json

class RecipeData:
    def __init__(self, data_dir=None):
        """
        Инициализация данных о рецептах
        
        Args:
            data_dir (str): Путь к директории с данными MealRec+H
        """
        # Проверяем, запущены ли мы в Docker
        if os.path.exists('/.dockerenv'):
            # Путь внутри Docker контейнера
            self.data_dir = data_dir or "/app/MealRec+H"
        else:
            # Путь для локального запуска
            self.data_dir = data_dir or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MealRec+H")
        
        print(f"Loading recipe data from {self.data_dir}")
        
        # Создаем словарь с категориями
        self.category_names = {
            0: "Main dish",
            1: "Side dish",
            2: "Dessert"
        }
        
        # Загружаем соответствие ID рецептов и их названий
        self.course2index_path = os.path.join(self.data_dir, "meta_data", "course2index.txt")
        self.course2index = self._load_course2index()
        
        # Загружаем категории рецептов
        self.course_category_path = os.path.join(self.data_dir, "course_category.txt")
        self.course_categories = self._load_course_categories()
        
        # Загружаем подробную информацию о рецептах из course.csv
        self.course_csv_path = os.path.join(self.data_dir, "meta_data", "extracted", "course.csv")
        self.course_info = self._load_course_info()
        
        # Создаем словарь с информацией о рецептах
        self.recipes = self._create_recipe_info()
    
    def _load_course2index(self):
        """
        Загружает соответствие ID рецептов и их названий
        
        Returns:
            dict: Словарь {index: course_id}
        """
        course2index = {}
        try:
            with open(self.course2index_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        course_id, index = parts
                        course2index[int(index)] = int(course_id)
        except Exception as e:
            print(f"Error loading course2index: {e}")
        
        return course2index
    
    def _load_course_categories(self):
        """
        Загружает категории рецептов
        
        Returns:
            dict: Словарь {course_index: category}
        """
        course_categories = {}
        try:
            with open(self.course_category_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 2:
                        course_index, category = parts
                        course_categories[int(course_index)] = int(category)
        except Exception as e:
            print(f"Error loading course_categories: {e}")
        
        return course_categories
    
    def _load_course_info(self):
        """
        Загружает подробную информацию о рецептах из course.csv
        
        Returns:
            dict: Словарь {course_id: {name, category, image_url, ingredients, cooking_directions}}
        """
        course_info = {}
        try:
            # Проверяем, существует ли файл
            if os.path.exists(self.course_csv_path):
                print(f"Loading data from {self.course_csv_path}...")
                
                # Читаем файл с помощью pandas
                df = pd.read_csv(self.course_csv_path, encoding='utf-8')
                
                # Преобразуем DataFrame в словарь
                for _, row in df.iterrows():
                    course_id = int(row['course_id'])
                    
                    # Обрабатываем инструкции по приготовлению
                    cooking_directions = row.get('cooking_directions', '{}')
                    parsed_directions = self._parse_cooking_directions(cooking_directions)
                    
                    course_info[course_id] = {
                        'name': row['course_name'],
                        'category': row['category'],
                        'image_url': row.get('image_url', ''),
                        'ingredients': row.get('ingredients', '').split('^'),
                        'cooking_directions': parsed_directions
                    }
            else:
                print(f"File {self.course_csv_path} not found")
        except Exception as e:
            print(f"Error loading course_info: {e}")
        
        return course_info
    
    def _parse_cooking_directions(self, cooking_directions_str):
        """
        Парсит строку с инструкциями по приготовлению
        
        Args:
            cooking_directions_str (str): Строка с инструкциями в формате JSON
            
        Returns:
            str: Текст с инструкциями
        """
        # Если входное значение уже словарь
        if isinstance(cooking_directions_str, dict):
            cooking_directions = cooking_directions_str
            if 'directions' in cooking_directions:
                directions = cooking_directions['directions']
                return self._format_directions(directions)
            return str(cooking_directions_str)
        
        # Если входное значение строка
        if isinstance(cooking_directions_str, str):
            # Метод 1: Пробуем парсить как JSON
            try:
                cooking_directions_str_fixed = cooking_directions_str.replace("u'", "'").replace("'", '"')
                cooking_directions = json.loads(cooking_directions_str_fixed)
                if isinstance(cooking_directions, dict) and 'directions' in cooking_directions:
                    directions = cooking_directions['directions']
                    return self._format_directions(directions)
            except json.JSONDecodeError:
                pass  # Молча переходим к следующему методу
            
            # Метод 2: Пробуем обработать как строку напрямую
            if cooking_directions_str.startswith("{'directions':"):
                try:
                    start_idx = cooking_directions_str.find("'directions': ") + len("'directions': ")
                    if start_idx < len(cooking_directions_str):
                        if cooking_directions_str[start_idx] == 'u':
                            start_idx += 1
                        if start_idx < len(cooking_directions_str) and cooking_directions_str[start_idx] in ["'", '"']:
                            start_idx += 1
                            
                        end_idx = cooking_directions_str.rfind("'")
                        if end_idx > start_idx:
                            directions = cooking_directions_str[start_idx:end_idx]
                            return self._format_directions(directions)
                except Exception:
                    pass  # Молча переходим к следующему методу
            
            # Метод 3: Просто очистить строку от лишних символов
            return cooking_directions_str.replace("{'directions': u'", "").replace("'}", "").replace("\\n", "\n")
        
        # Если ничего не сработало, возвращаем как есть
        return str(cooking_directions_str)
    
    def _format_directions(self, directions):
        """
        Форматирует инструкции по приготовлению
        
        Args:
            directions (str): Строка с инструкциями
            
        Returns:
            str: Отформатированный текст с инструкциями
        """
        # Удаляем префикс 'u' из unicode-строк, если он есть
        if isinstance(directions, str) and (directions.startswith('u"') or directions.startswith("u'")):
            directions = directions[1:]
        
        # Форматируем инструкции для лучшей читаемости
        formatted_directions = directions.replace('\\n', '\n').replace('Prep\n', 'Preparation: ')
        formatted_directions = formatted_directions.replace('Cook\n', 'Cooking: ')
        formatted_directions = formatted_directions.replace('Ready In\n', 'Ready in: ')
        
        # Разбиваем на абзацы для лучшей читаемости
        paragraphs = formatted_directions.split('\n')
        formatted_text = ""
        
        # Первые строки обычно содержат время приготовления
        time_info = []
        for i, para in enumerate(paragraphs[:6]):
            if ':' in para and any(time in para for time in ['Preparation:', 'Cooking:', 'Ready in:']):
                time_info.append(para.strip())
        
        # Добавляем информацию о времени, если она есть
        if time_info:
            formatted_text += "⏱️ " + " | ".join(time_info) + "\n\n"
        
        # Добавляем инструкции по приготовлению
        formatted_text += "Detailed description:\n\n"
        
        # Разделяем текст инструкций на логические шаги
        # Объединяем все параграфы, кроме времени приготовления
        instruction_text = ""
        for para in paragraphs:
            if not any(time in para for time in ['Preparation:', 'Cooking:', 'Ready in:']):
                if para.strip():
                    instruction_text += para.strip() + " "
        
        # Разделяем инструкции на логические шаги
        # Обычно шаги разделяются точками
        if instruction_text:
            # Разбиваем текст по точкам, но сохраняем точки
            steps = []
            for step in instruction_text.split('.'):
                if step.strip():
                    steps.append(step.strip() + '.')
            
            # Группируем короткие шаги вместе
            grouped_steps = []
            current_group = ""
            
            for step in steps:
                # Если шаг слишком короткий, добавляем его к текущей группе
                if len(step) < 40 and current_group:
                    current_group += " " + step
                else:
                    # Если текущая группа не пуста, добавляем ее в список
                    if current_group:
                        grouped_steps.append(current_group)
                    current_group = step
            
            # Добавляем последнюю группу
            if current_group:
                grouped_steps.append(current_group)
            
            # Добавляем шаги к тексту
            formatted_text += "\n\n".join(grouped_steps)
        
        return formatted_text.strip()
    
    def _create_recipe_info(self):
        """
        Создает словарь с информацией о рецептах
        
        Returns:
            dict: Словарь {recipe_id: {"name": name, "category": category, "description": description}}
        """
        recipes = {}
        
        # Создаем описания для рецептов
        for index, course_id in self.course2index.items():
            category_index = self.course_categories.get(index, 0)
            category = self.category_names.get(category_index, "Unknown category")
            
            # Ищем информацию о рецепте в course_info
            course_info = self.course_info.get(course_id, {})
            
            # Создаем название рецепта
            name = course_info.get('name', f"Recipe #{course_id}")
            
            # Создаем описание рецепта
            description = f"Category: {category}\n\n"
            
            # Добавляем ингредиенты, если они есть
            ingredients = course_info.get('ingredients', [])
            if ingredients and ingredients[0]:
                description += "Ingredients:\n"
                for ingredient in ingredients:
                    description += f"- {ingredient}\n"
                description += "\n"
            
            # Добавляем инструкции по приготовлению, если они есть
            cooking_directions = course_info.get('cooking_directions', '')
            if cooking_directions:
                description += "Description:\n" + cooking_directions
            else:
                # Если нет подробной информации, добавляем общее описание
                if category_index == 0:
                    description += "Main dish - a central dish of a meal, usually contains protein (meat, fish, legumes)."
                elif category_index == 1:
                    description += "Side dish - an additional dish served alongside the main dish."
                else:
                    description += "Dessert - a sweet dish served at the end of a meal."
            
            # Добавляем URL изображения, если оно есть
            image_url = course_info.get('image_url', '')
            
            # Добавляем рецепт в словарь
            recipes[index] = {
                "name": name,
                "category": category,
                "description": description,
                "image_url": image_url
            }
        
        return recipes
    
    def get_recipe_info(self, recipe_id):
        """
        Получает информацию о рецепте по его ID
        
        Args:
            recipe_id (int): ID рецепта
            
        Returns:
            dict: Информация о рецепте {"name": name, "category": category, "description": description, "image_url": image_url}
        """
        # Если рецепт не найден, возвращаем заглушку
        if recipe_id not in self.recipes:
            return {
                "name": f"Recipe #{recipe_id}",
                "category": "Unknown category",
                "description": "Unfortunately, information about this recipe is not available.",
                "image_url": ""
            }
        
        return self.recipes[recipe_id]

# Пример использования
if __name__ == "__main__":
    recipe_data = RecipeData()
    
    # Получаем информацию о рецепте
    recipe_info = recipe_data.get_recipe_info(0)
    print(f"Название: {recipe_info['name']}")
    print(f"Категория: {recipe_info['category']}")
    print(f"Описание: {recipe_info['description']}")
    print(f"URL изображения: {recipe_info['image_url']}") 