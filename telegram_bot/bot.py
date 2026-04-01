#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import logging
import pickle
from telegram import Update, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import Updater, CommandHandler, CallbackContext, CallbackQueryHandler, ConversationHandler, MessageHandler, Filters

from data_loader import RecipeRecommender

# Настройка логирования
logging.basicConfig(format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Состояния для ConversationHandler
START, CATEGORY, RECIPE, SIMILAR, RECOMMEND, FILTERS, ADD_INGREDIENT, REMOVE_INGREDIENT, DELETE_INGREDIENT = range(9)

# Словарь для хранения данных пользователей
user_data = {}

class RecipeRecommenderBot:
    def __init__(self, token, data_path, model_path=None):
        """
        Инициализация бота
        
        Args:
            token (str): Токен Telegram API
            data_path (str): Путь к директории с данными
            model_path (str): Путь к сохраненной модели (если есть)
        """
        self.token = token
        
        # Инициализируем рекомендательную систему
        self.recommender = RecipeRecommender(data_path, model_path)
        
        # Словарь для хранения пользователей
        self.users = {}
        self.load_users()
        
        # Создаем Updater и передаем ему токен бота
        self.updater = Updater(token)
        
        # Получаем диспетчер для регистрации обработчиков
        self.dispatcher = self.updater.dispatcher
        
        # Регистрируем обработчики команд
        self.register_handlers()
    
    def load_users(self):
        """Загрузка данных о пользователях из файла"""
        try:
            if os.path.exists('users.pickle'):
                with open('users.pickle', 'rb') as f:
                    self.users = pickle.load(f)
                logger.info(f"Loaded {len(self.users)} users")
        except Exception as e:
            logger.error(f"Error loading users: {e}")
    
    def save_users(self):
        """Сохранение данных о пользователях в файл"""
        try:
            with open('users.pickle', 'wb') as f:
                pickle.dump(self.users, f)
            logger.info(f"Saved {len(self.users)} users")
        except Exception as e:
            logger.error(f"Error saving users: {e}")
    
    def register_handlers(self):
        """Регистрация обработчиков команд"""
        # Регистрируем обработчики команд
        self.dispatcher.add_handler(CommandHandler("start", self.start))
        self.dispatcher.add_handler(CommandHandler("help", self.help_command))
        
        # Регистрируем обработчик для кнопок
        self.dispatcher.add_handler(CallbackQueryHandler(self.button))
        
        # Регистрируем обработчики для текстовых сообщений
        # Используем фильтр по состоянию пользователя, хранящемуся в user_data
        self.dispatcher.add_handler(MessageHandler(
            Filters.text & ~Filters.command & Filters.regex("^(?!/).*$"),
            self.handle_text_message
        ))
        
        # Обработчик для неизвестных команд
        self.dispatcher.add_handler(MessageHandler(Filters.command, self.unknown))
        
        # Обработчик ошибок
        self.dispatcher.add_error_handler(self.error)
    
    def start(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /start"""
        user = update.effective_user
        user_id = user.id
        
        # Сохраняем информацию о пользователе
        if user_id not in self.users:
            self.users[user_id] = {
                'username': user.username,
                'first_name': user.first_name,
                'last_name': user.last_name,
                'viewed_recipes': [],
                'liked_recipes': [],
                'excluded_ingredients': [],
                'required_ingredients': [],
                'current_page': 0
            }
            self.save_users()
        elif 'excluded_ingredients' not in self.users[user_id]:
            self.users[user_id]['excluded_ingredients'] = []
            self.users[user_id]['required_ingredients'] = []
            self.users[user_id]['current_page'] = 0
            self.save_users()
        
        # Создаем клавиатуру с кнопками
        keyboard = [
            [InlineKeyboardButton("🍽️ Popular Recipes", callback_data='popular')],
            [InlineKeyboardButton("🔍 Recommendations for Me", callback_data='recommend')],
            [InlineKeyboardButton("❤️ Favorite Recipes", callback_data='liked_recipes')],
            [InlineKeyboardButton("⚙️ Filter Settings", callback_data='filters')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем приветственное сообщение
        update.message.reply_text(
            f'Hello, {user.first_name}! 👋\n\n'
            f'I am a recipe recommendation bot based on your preferences. Thank you for choosing me!\n\n'
            f'Select an option:',
            reply_markup=reply_markup
        )
        
        return START
    
    def help_command(self, update: Update, context: CallbackContext) -> None:
        """Обработчик команды /help"""
        update.message.reply_text(
            'I am a recipe recommendation bot based on the SASRec model! 🍽️\n\n'
            'Available commands:\n'
            '/start - Start working with the bot\n'
            '/help - Show this message\n\n'
            'You can also use buttons for navigation and recipe search.'
        )
    
    def button(self, update: Update, context: CallbackContext) -> None:
        """Обработчик нажатий на кнопки"""
        query = update.callback_query
        
        try:
            # Отвечаем на callback query, чтобы убрать "часики" у кнопки
            query.answer()
            
            user_id = update.effective_user.id
            callback_data = query.data
            
            # Обработка различных типов кнопок
            if callback_data == 'popular':
                self.show_popular_recipes(query, user_id, offset=0)
            elif callback_data.startswith('popular_more_'):
                offset = int(callback_data.split('_')[-1])
                self.show_popular_recipes(query, user_id, offset=offset)
            elif callback_data.startswith('popular_prev_'):
                offset = int(callback_data.split('_')[-1])
                self.show_popular_recipes(query, user_id, offset=offset)
            elif callback_data.startswith('recipe_'):
                recipe_id = int(callback_data.split('_')[1])
                self.show_recipe_details(query, recipe_id, user_id)
            elif callback_data == 'recommend':
                self.show_recommendations(query, user_id, offset=0)
            elif callback_data.startswith('recommend_more_'):
                offset = int(callback_data.split('_')[-1])
                self.show_recommendations(query, user_id, offset=offset)
            elif callback_data.startswith('recommend_prev_'):
                offset = int(callback_data.split('_')[-1])
                self.show_recommendations(query, user_id, offset=offset)
            elif callback_data == 'back_to_main':
                self.back_to_main_menu(query, user_id)
            elif callback_data.startswith('similar_'):
                parts = callback_data.split('_')
                recipe_id = int(parts[1])
                offset = 0
                if len(parts) > 2:
                    offset = int(parts[2])
                self.show_similar_recipes(query, recipe_id, user_id, offset=offset)
            elif callback_data.startswith('like_'):
                recipe_id = int(callback_data.split('_')[1])
                self.like_recipe(query, recipe_id, user_id)
            elif callback_data == 'liked_recipes':
                self.show_liked_recipes(query, user_id, offset=0)
            elif callback_data.startswith('liked_more_'):
                offset = int(callback_data.split('_')[-1])
                self.show_liked_recipes(query, user_id, offset=offset)
            elif callback_data.startswith('liked_prev_'):
                offset = int(callback_data.split('_')[-1])
                self.show_liked_recipes(query, user_id, offset=offset)
            elif callback_data == 'filters':
                self.show_filters(query, user_id)
            elif callback_data == 'add_ingredient':
                self.add_ingredient_prompt(query, user_id)
            elif callback_data == 'remove_ingredient':
                self.remove_ingredient_prompt(query, user_id)
            elif callback_data == 'delete_specific_ingredient':
                self.delete_specific_ingredient_prompt(query, user_id)
            elif callback_data == 'clear_filters':
                self.clear_filters(query, user_id)
        except Exception as e:
            # Обрабатываем ошибки, связанные с устаревшими запросами
            logger.error(f"Error handling button: {e}")
            
            # Если возможно, отправляем сообщение пользователю
            try:
                if hasattr(query, 'message') and query.message:
                    chat_id = query.message.chat_id
                    context.bot.send_message(
                        chat_id=chat_id,
                        text="An error occurred while processing your request. Please try again or use the /start command to restart the bot."
                    )
            except Exception as inner_e:
                logger.error(f"Error sending error message: {inner_e}")
    
    def show_popular_recipes(self, query, user_id, offset=0):
        """Показать популярные рецепты"""
        # Сохраняем текущую страницу пользователя
        if user_id in self.users:
            self.users[user_id]['current_page'] = offset // 10
            self.save_users()
        
        # Сохраняем информацию о последнем запросе пользователя
        if user_id not in user_data:
            user_data[user_id] = {}
        user_data[user_id]['last_request'] = 'popular'
        
        # Получаем больше рецептов, чем нужно, чтобы применить фильтрацию
        popular_recipes = self.recommender.get_popular_recipes(30, offset)
        
        # Применяем фильтры пользователя
        filtered_recipes = self.apply_filters(popular_recipes, user_id)
        
        # Ограничиваем до 10 рецептов для отображения
        display_recipes = filtered_recipes[:10]
        
        # Создаем клавиатуру с рецептами
        keyboard = []
        for recipe_id in display_recipes:
            keyboard.append([InlineKeyboardButton(
                self.recommender.get_recipe_name(recipe_id), 
                callback_data=f'recipe_{recipe_id}'
            )])
        
        # Добавляем кнопки навигации
        navigation_buttons = []
        
        # Кнопка "Назад", если не на первой странице
        if offset > 0:
            prev_offset = max(0, offset - 10)
            navigation_buttons.append(InlineKeyboardButton("⬅️ Previous", callback_data=f'popular_prev_{prev_offset}'))
        
        # Всегда добавляем кнопку "Вперед"
        next_offset = offset + 10
        navigation_buttons.append(InlineKeyboardButton("Next ➡️", callback_data=f'popular_more_{next_offset}'))
        
        # Добавляем кнопки навигации
        keyboard.append(navigation_buttons)
        
        # Добавляем кнопку возврата в главное меню
        keyboard.append([InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')])
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Отправляем новое сообщение со списком популярных рецептов
        try:
            context = query.bot
            chat_id = query.message.chat_id
            title = "🔝 Top Recipes:"
            if offset > 0:
                title = f"🔝 Top Recipes (page {offset//10 + 1}):"
            
            filters_info = self.get_filters_info(user_id)
            if filters_info:
                title += "\n\n" + filters_info
                
            context.send_message(
                chat_id=chat_id,
                text=f"{title}\n\nSelect a recipe to learn more:",
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending popular recipes: {e}")
    
    def show_recipe_details(self, query, recipe_id, user_id):
        """Показать детали рецепта"""
        # Добавляем рецепт в просмотренные
        if user_id in self.users:
            if 'viewed_recipes' not in self.users[user_id]:
                self.users[user_id]['viewed_recipes'] = []
            
            if recipe_id not in self.users[user_id]['viewed_recipes']:
                self.users[user_id]['viewed_recipes'].append(recipe_id)
                self.save_users()
        
        # Получаем информацию о рецепте
        recipe_info = self.recommender.recipe_data.get_recipe_info(recipe_id)
        recipe_name = recipe_info['name']
        recipe_description = self.recommender.get_recipe_description(recipe_id)
        image_url = recipe_info.get('image_url', '')
        
        # Проверяем, лайкнул ли пользователь этот рецепт
        is_liked = False
        if user_id in self.users and 'liked_recipes' in self.users[user_id]:
            is_liked = recipe_id in self.users[user_id]['liked_recipes']
        
        # Определяем, с какого экрана пришел пользователь
        # Сохраняем текущую страницу пользователя
        current_page = 0
        if user_id in self.users and 'current_page' in self.users[user_id]:
            current_page = self.users[user_id]['current_page']
        
        # Получаем информацию о последнем запросе пользователя
        last_request = user_data.get(user_id, {}).get('last_request', 'popular')
        offset = current_page * 10

        # Получаем список всех рецептов для навигации
        # Используем большой диапазон, чтобы охватить больше рецептов
        if last_request == 'popular':
            all_recipes = self.recommender.get_popular_recipes(100, 0)
        elif last_request == 'recommend':
            all_recipes = self.recommender.get_recommendations_for_user(user_id, 100, 0)
        elif last_request == 'liked':
            if user_id in self.users and 'liked_recipes' in self.users[user_id]:
                all_recipes = self.users[user_id]['liked_recipes']
            else:
                all_recipes = []
        else:
            # Если контекст неизвестен, получаем популярные рецепты
            all_recipes = self.recommender.get_popular_recipes(100, 0)

        # Определяем индекс текущего рецепта и соседние рецепты
        try:
            current_index = all_recipes.index(recipe_id)
            prev_recipe_id = all_recipes[current_index - 1] if current_index > 0 else None
            next_recipe_id = all_recipes[current_index + 1] if current_index < len(all_recipes) - 1 else None
        except (ValueError, IndexError):
            # Если рецепт не найден в списке
            prev_recipe_id = None
            next_recipe_id = None
            
            # Попробуем найти ближайшие рецепты по ID
            try:
                # Получаем все ID рецептов
                all_ids = sorted(self.recommender.recipe_data.recipes.keys())
                if recipe_id in all_ids:
                    idx = all_ids.index(recipe_id)
                    prev_recipe_id = all_ids[idx - 1] if idx > 0 else None
                    next_recipe_id = all_ids[idx + 1] if idx < len(all_ids) - 1 else None
            except Exception as e:
                logger.error(f"Error finding adjacent recipes: {e}")

        # Создаем клавиатуру с кнопками действий
        keyboard = [
            [InlineKeyboardButton((f"❌ Remove from favorites" if is_liked else f"👍 Add to favorites"), 
                                 callback_data=f'like_{recipe_id}')],
            [InlineKeyboardButton("🔍 Similar recipes", callback_data=f'similar_{recipe_id}')]
        ]
        
        # Добавляем кнопки навигации между рецептами - всегда добавляем обе кнопки, если есть хотя бы одна
        navigation_buttons = []
        
        if prev_recipe_id is not None:
            navigation_buttons.append(InlineKeyboardButton("⬅️ Previous", callback_data=f'recipe_{prev_recipe_id}'))
        
        if next_recipe_id is not None:
            navigation_buttons.append(InlineKeyboardButton("Next ➡️", callback_data=f'recipe_{next_recipe_id}'))
            
        if navigation_buttons:
            keyboard.append(navigation_buttons)
        
        # Добавляем кнопку "Назад" к списку рецептов
        back_buttons = []
        
        if last_request == 'popular':
            back_buttons.append(InlineKeyboardButton("🔙 Back to popular", callback_data=f'popular_more_{offset}'))
        elif last_request == 'recommend':
            back_buttons.append(InlineKeyboardButton("🔙 Back to recommendations", callback_data=f'recommend_more_{offset}'))
        elif last_request == 'liked':
            back_buttons.append(InlineKeyboardButton("🔙 Back to favorites", callback_data=f'liked_more_{offset}'))
        
        # Добавляем кнопку возврата в главное меню
        back_buttons.append(InlineKeyboardButton("🏠 Back to main menu", callback_data='back_to_main'))
        
        # Добавляем кнопки навигации
        keyboard.append(back_buttons)
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Удаляем предыдущее сообщение с кнопками
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        context = query.bot
        chat_id = query.message.chat_id
        
        # Если есть URL изображения, отправляем его отдельным сообщением
        if image_url:
            try:
                # Отправляем фото с названием рецепта
                context.send_photo(
                    chat_id=chat_id,
                    photo=image_url,
                    caption=f"🍽️ {recipe_name}"
                )
            except Exception as e:
                logger.error(f"Error sending image: {e}")
        
        # Отправляем описание рецепта отдельным сообщением
        try:
            context.send_message(
                chat_id=chat_id,
                text=f"🍽️ {recipe_name}\n\n{recipe_description}"
            )
        except Exception as e:
            logger.error(f"Error sending recipe description: {e}")
            # В случае ошибки отправляем сокращенное описание
            try:
                context.send_message(
                    chat_id=chat_id,
                    text=f"��️ {recipe_name}\n\nUnfortunately, the recipe description is too long for display."
                )
            except Exception as e2:
                logger.error(f"Error sending fallback message: {e2}")
        
        # Отправляем кнопки отдельным сообщением
        try:
            context.send_message(
                chat_id=chat_id,
                text="Select an action:",
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending action buttons: {e}")
    
    def show_similar_recipes(self, query, recipe_id, user_id, offset=0):
        """Показать похожие рецепты"""
        recipe_name = self.recommender.get_recipe_name(recipe_id)
        recipe_info = self.recommender.recipe_data.get_recipe_info(recipe_id)
        recipe_category = recipe_info.get('category', '')
        
        similar_recipes = self.recommender.get_similar_recipes(recipe_id, 5, offset)
        
        # Создаем клавиатуру с рецептами
        keyboard = []
        for similar_id in similar_recipes:
            similar_info = self.recommender.recipe_data.get_recipe_info(similar_id)
            similar_name = similar_info.get('name', f'Recipe #{similar_id}')
            similar_category = similar_info.get('category', '')
            
            # Добавляем информацию о категории в название кнопки, если она отличается
            button_text = similar_name
            if similar_category and similar_category != recipe_category:
                button_text = f"{similar_name} ({similar_category})"
                
            keyboard.append([InlineKeyboardButton(
                button_text, 
                callback_data=f'recipe_{similar_id}'
            )])
        
        # Добавляем кнопку "Еще рецепты", если есть еще рецепты
        next_offset = offset + 5
        if len(similar_recipes) == 5:  # Если получили полную страницу, вероятно есть еще
            keyboard.append([InlineKeyboardButton("🔄 More similar recipes", callback_data=f'similar_{recipe_id}_{next_offset}')])
        
        # Добавляем кнопки навигации
        back_buttons = []
        
        # Добавляем кнопку возврата к рецепту
        back_buttons.append(InlineKeyboardButton("🔙 Back to recipe", callback_data=f'recipe_{recipe_id}'))
        
        # Определяем, откуда пришел пользователь изначально
        last_request = user_data.get(user_id, {}).get('last_request', 'popular')
        current_page = 0
        if user_id in self.users and 'current_page' in self.users[user_id]:
            current_page = self.users[user_id]['current_page']
        offset_original = current_page * 10
        
        # Добавляем кнопку возврата к исходному списку
        if last_request == 'popular':
            back_buttons.append(InlineKeyboardButton("🔙 Back to popular", callback_data=f'popular_more_{offset_original}'))
        elif last_request == 'recommend':
            back_buttons.append(InlineKeyboardButton("🔙 Back to recommendations", callback_data=f'recommend_more_{offset_original}'))
        elif last_request == 'liked':
            back_buttons.append(InlineKeyboardButton("🔙 Back to favorites", callback_data=f'liked_more_{offset_original}'))
        
        # Добавляем кнопку возврата в главное меню
        keyboard.append(back_buttons)
        keyboard.append([InlineKeyboardButton("🏠 Back to main menu", callback_data='back_to_main')])
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Пытаемся удалить предыдущее сообщение с кнопками
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Формируем текст с объяснением
        explanation_text = f"🔍 Recipes similar to \"{recipe_name}\":"
        if offset > 0:
            explanation_text = f"🔍 Recipes similar to \"{recipe_name}\" (page {offset//5 + 1}):"
            
        if recipe_category:
            explanation_text += f"\n\nCategory: {recipe_category}"
            
        explanation_text += "\n\nThese recipes are selected based on category similarity, ingredient similarity, and popularity.\n\nSelect a recipe to learn more:"
        
        # Отправляем новое сообщение с похожими рецептами
        try:
            context = query.bot
            chat_id = query.message.chat_id
            context.send_message(
                chat_id=chat_id,
                text=explanation_text,
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending similar recipes: {e}")
    
    def show_recommendations(self, query, user_id, offset=0):
        """Показать персональные рекомендации"""
        # Сохраняем текущую страницу пользователя
        if user_id in self.users:
            self.users[user_id]['current_page'] = offset // 10
            self.save_users()
            
        # Сохраняем информацию о последнем запросе пользователя
        if user_id not in user_data:
            user_data[user_id] = {}
        user_data[user_id]['last_request'] = 'recommend'
            
        # Проверяем, есть ли у пользователя лайкнутые рецепты
        liked_recipes = []
        if user_id in self.users and 'liked_recipes' in self.users[user_id]:
            liked_recipes = self.users[user_id]['liked_recipes']
        
        # Обновляем последовательность пользователя на основе лайкнутых рецептов
        if liked_recipes:
            self.recommender.update_user_sequence(user_id, liked_recipes)
            print(f"Sequence updated for user {user_id} with {len(liked_recipes)} liked recipes")
        else:
            print(f"User {user_id} has no liked recipes")
        
        # Получаем больше рекомендаций, чем нужно, чтобы применить фильтрацию
        print('user_id recommendations', user_id)
        recommendations = self.recommender.get_recommendations_for_user(user_id, 30, offset)
        
        # Применяем фильтры пользователя
        filtered_recommendations = self.apply_filters(recommendations, user_id)
        
        # Ограничиваем до 10 рецептов для отображения
        display_recommendations = filtered_recommendations[:10]
        
        # Создаем клавиатуру с рецептами
        keyboard = []
        for recipe_id in display_recommendations:
            keyboard.append([InlineKeyboardButton(
                self.recommender.get_recipe_name(recipe_id), 
                callback_data=f'recipe_{recipe_id}'
            )])
        
        # Добавляем кнопки навигации
        navigation_buttons = []
        
        # Кнопка "Назад", если не на первой странице
        if offset > 0:
            prev_offset = max(0, offset - 10)
            navigation_buttons.append(InlineKeyboardButton("⬅️ Previous", callback_data=f'recommend_prev_{prev_offset}'))
        
        # Всегда добавляем кнопку "Вперед"
        next_offset = offset + 10
        navigation_buttons.append(InlineKeyboardButton("Next ➡️", callback_data=f'recommend_more_{next_offset}'))
        
        # Добавляем кнопки навигации
        keyboard.append(navigation_buttons)
        
        # Добавляем кнопку возврата в главное меню
        keyboard.append([InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')])
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Отправляем новое сообщение с рекомендациями
        try:
            context = query.bot
            chat_id = query.message.chat_id
            title = "🌟 Personal recommendations for you based on SASRec:"
            if offset > 0:
                title = f"🌟 Personal recommendations (page {offset//10 + 1}):"
            
            filters_info = self.get_filters_info(user_id)
            if filters_info:
                title += "\n\n" + filters_info
                
            context.send_message(
                chat_id=chat_id,
                text=f"{title}\n\nSelect a recipe to learn more:",
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending recommendations: {e}")
    
    def apply_filters(self, recipes, user_id):
        """Применить фильтры пользователя к списку рецептов"""
        if user_id not in self.users:
            return recipes[:10]  # Возвращаем первые 10 рецептов без фильтрации
        
        excluded_ingredients = self.users[user_id].get('excluded_ingredients', [])
        required_ingredients = self.users[user_id].get('required_ingredients', [])
        
        # Если нет фильтров, возвращаем исходный список
        if not excluded_ingredients and not required_ingredients:
            return recipes[:10]
        
        # Список рецептов, прошедших фильтрацию
        filtered_recipes = []
        
        # Устанавливаем максимальное количество итераций для предотвращения зацикливания
        max_iterations = 3
        current_iteration = 0
        offset = 0
        
        while len(filtered_recipes) < 10 and current_iteration < max_iterations:
            # Получаем следующий батч рецептов
            if current_iteration == 0:
                batch_recipes = recipes
            else:
                batch_recipes = self.recommender.get_popular_recipes(30, offset)
            
            # Если больше нет рецептов, выходим из цикла
            if not batch_recipes:
                break
                
            # Перебираем рецепты в текущем батче
            for recipe_id in batch_recipes:
                # Получаем информацию о рецепте
                recipe_info = self.recommender.recipe_data.get_recipe_info(recipe_id)
                description = recipe_info.get('description', '')
                
                # Извлекаем секцию с ингредиентами из описания
                ingredients_section = ""
                if "Ingredients:" in description:
                    # Находим начало и конец секции с ингредиентами
                    start_idx = description.find("Ingredients:")
                    end_idx = description.find("\n\n", start_idx)
                    
                    if end_idx == -1:  # Если нет двойного перевода строки, берем до конца
                        ingredients_section = description[start_idx:]
                    else:
                        ingredients_section = description[start_idx:end_idx]
                    
                    ingredients_section = ingredients_section.lower()
                
                # Если секция ингредиентов не найдена, пропускаем рецепт
                if not ingredients_section and (excluded_ingredients or required_ingredients):
                    continue
                
                # Проверяем, содержит ли рецепт исключенные ингредиенты
                exclude = False
                for ingredient in excluded_ingredients:
                    ingredient_lower = ingredient.lower()
                    if ingredient_lower in ingredients_section:
                        exclude = True
                        break
                
                if exclude:
                    continue  # Пропускаем рецепт с исключенным ингредиентом
                
                # Проверяем, содержит ли рецепт все обязательные ингредиенты
                include = True
                for ingredient in required_ingredients:
                    ingredient_lower = ingredient.lower()
                    if ingredient_lower not in ingredients_section:
                        include = False
                        break
                
                if not include:
                    continue  # Пропускаем рецепт без обязательного ингредиента
                
                # Добавляем рецепт, прошедший все проверки, если его ещё нет в списке
                if recipe_id not in filtered_recipes:
                    filtered_recipes.append(recipe_id)
                
                # Если набрали 10 рецептов, останавливаемся
                if len(filtered_recipes) >= 10:
                    break
            
            # Увеличиваем смещение для следующей итерации
            offset += len(batch_recipes)
            current_iteration += 1
        
        # Если не удалось найти ни одного рецепта, соответствующего фильтрам,
        # возвращаем первые 10 рецептов без фильтрации
        if not filtered_recipes:
            return recipes[:10]
            
        return filtered_recipes
    
    def get_filters_info(self, user_id):
        """Получить информацию о применяемых фильтрах"""
        if user_id not in self.users:
            return ""
        
        excluded_ingredients = self.users[user_id].get('excluded_ingredients', [])
        required_ingredients = self.users[user_id].get('required_ingredients', [])
        
        if not excluded_ingredients and not required_ingredients:
            return ""
        
        filters_info = "🔍 Filters applied:"
        
        if required_ingredients:
            filters_info += "\n✅ Required: " + ", ".join(required_ingredients)
        
        if excluded_ingredients:
            filters_info += "\n❌ Excluded: " + ", ".join(excluded_ingredients)
        
        return filters_info
    
    def like_recipe(self, query, recipe_id, user_id):
        """Добавить/удалить рецепт из избранного"""
        if user_id not in self.users:
            self.users[user_id] = {'liked_recipes': []}
        
        if 'liked_recipes' not in self.users[user_id]:
            self.users[user_id]['liked_recipes'] = []
        
        # Проверяем, есть ли рецепт в избранном
        is_liked = recipe_id in self.users[user_id]['liked_recipes']
        
        # Добавляем или удаляем рецепт из избранного
        if is_liked:
            self.users[user_id]['liked_recipes'].remove(recipe_id)
            action_text = "removed from favorites"
        else:
            self.users[user_id]['liked_recipes'].append(recipe_id)
            action_text = "added to favorites"
            
            # Обновляем последовательность пользователя в рекомендательной системе
            self.recommender.update_user_sequence(user_id, self.users[user_id]['liked_recipes'])
        
        # Сохраняем изменения
        self.save_users()
        
        # Обновляем только клавиатуру, не отправляя новое сообщение
        # Получаем информацию о рецепте
        recipe_info = self.recommender.recipe_data.get_recipe_info(recipe_id)
        
        # Проверяем, лайкнул ли пользователь этот рецепт
        is_liked = recipe_id in self.users[user_id]['liked_recipes']
        
        # Создаем клавиатуру с кнопками действий
        keyboard = [
            [InlineKeyboardButton((f"❌ Remove from favorites" if is_liked else f"👍 Add to favorites"), 
                                 callback_data=f'like_{recipe_id}')],
            [InlineKeyboardButton("🔍 Similar recipes", callback_data=f'similar_{recipe_id}')],
            [InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')]
        ]
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Редактируем только клавиатуру текущего сообщения
        try:
            query.edit_message_reply_markup(reply_markup=reply_markup)
        except Exception as e:
            logger.error(f"Error updating keyboard: {e}")
        
        # Отправляем уведомление
        query.answer(f"Recipe {action_text}!")
    
    def back_to_main_menu(self, query, user_id):
        """Вернуться в главное меню"""
        # Создаем клавиатуру с кнопками
        keyboard = [
            [InlineKeyboardButton("🍽️ Popular Recipes", callback_data='popular')],
            [InlineKeyboardButton("🔍 Recommendations for Me", callback_data='recommend')],
            [InlineKeyboardButton("❤️ Favorite Recipes", callback_data='liked_recipes')],
            [InlineKeyboardButton("⚙️ Filter Settings", callback_data='filters')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Отправляем новое сообщение с главным меню
        try:
            context = query.bot
            chat_id = query.message.chat_id
            
            # Получаем имя пользователя
            user_name = "friend"
            if user_id in self.users and 'first_name' in self.users[user_id] and self.users[user_id]['first_name']:
                user_name = self.users[user_id]['first_name']
            
            # Формируем приветственное сообщение
            welcome_text = f'Hello, {user_name}! 👋\n\nI am a recipe recommendation bot based on your preferences. Select an option:'
            
            # Если есть активные фильтры, добавляем информацию о них
            filters_info = self.get_filters_info(user_id)
            if filters_info:
                welcome_text += f"\n\n{filters_info}"
            
            context.send_message(
                chat_id=chat_id,
                text=welcome_text,
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending main menu: {e}")
    
    def text_message(self, update: Update, context: CallbackContext) -> None:
        """Обработчик текстовых сообщений"""
        update.message.reply_text(
            "I understand only commands and buttons. Use the /start command to start."
        )
    
    def unknown(self, update: Update, context: CallbackContext) -> None:
        """Обработчик неизвестных команд"""
        update.message.reply_text(
            "Sorry, I don't know that command. Use /help to get the list of commands."
        )
    
    def error(self, update: Update, context: CallbackContext) -> None:
        """Обработчик ошибок"""
        logger.error(f"Update {update} caused error {context.error}")
        
        # Если возможно, отправляем сообщение пользователю
        if update.effective_message:
            update.effective_message.reply_text(
                "An error occurred while processing your request. Please try again or use the /start command to restart the bot."
            )
    
    def show_liked_recipes(self, query, user_id, offset=0):
        """Показать избранные рецепты"""
        # Сохраняем текущую страницу пользователя
        if user_id in self.users:
            self.users[user_id]['current_page'] = offset // 10
            self.save_users()
            
        # Сохраняем информацию о последнем запросе пользователя
        if user_id not in user_data:
            user_data[user_id] = {}
        user_data[user_id]['last_request'] = 'liked'
            
        # Проверяем, есть ли у пользователя избранные рецепты
        if user_id not in self.users or 'liked_recipes' not in self.users[user_id] or not self.users[user_id]['liked_recipes']:
            # Если нет избранных рецептов, отправляем сообщение
            try:
                query.delete_message()
            except Exception as e:
                logger.error(f"Error deleting message: {e}")
                
            context = query.bot
            chat_id = query.message.chat_id
            
            # Создаем клавиатуру с кнопкой возврата в главное меню
            keyboard = [[InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')]]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            context.send_message(
                chat_id=chat_id,
                text="❤️ You have no favorite recipes yet.\nAdd recipes to favorites by clicking the '👍 Add to favorites' button when viewing a recipe.",
                reply_markup=reply_markup
            )
            return
        
        # Получаем список избранных рецептов
        liked_recipes = self.users[user_id]['liked_recipes']
        
        # Применяем пагинацию
        paginated_recipes = liked_recipes[offset:offset+10]
        
        # Создаем клавиатуру с рецептами
        keyboard = []
        for recipe_id in paginated_recipes:
            keyboard.append([InlineKeyboardButton(
                self.recommender.get_recipe_name(recipe_id), 
                callback_data=f'recipe_{recipe_id}'
            )])
        
        # Добавляем кнопки навигации
        navigation_buttons = []
        
        # Кнопка "Назад", если не на первой странице
        if offset > 0:
            prev_offset = max(0, offset - 10)
            navigation_buttons.append(InlineKeyboardButton("⬅️ Previous", callback_data=f'liked_prev_{prev_offset}'))
        
        # Всегда добавляем кнопку "Вперед", если есть еще рецепты
        next_offset = offset + 10
        if next_offset < len(liked_recipes) or offset < max(0, len(liked_recipes) - 10):
            navigation_buttons.append(InlineKeyboardButton("Next ➡️", callback_data=f'liked_more_{next_offset}'))
        
        # Добавляем кнопки навигации, если они есть
        if navigation_buttons:
            keyboard.append(navigation_buttons)
        
        # Добавляем кнопку возврата в главное меню
        keyboard.append([InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')])
        
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Отправляем новое сообщение со списком избранных рецептов
        try:
            context = query.bot
            chat_id = query.message.chat_id
            title = "❤️ Your favorite recipes:"
            if offset > 0:
                title = f"❤️ Your favorite recipes (page {offset//10 + 1}):"
                
            context.send_message(
                chat_id=chat_id,
                text=f"{title}\n\nSelect a recipe to learn more:",
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending liked recipes: {e}")
    
    def show_filters(self, query, user_id):
        """Показать настройки фильтров"""
        # Получаем текущие фильтры пользователя
        excluded_ingredients = self.users[user_id].get('excluded_ingredients', [])
        required_ingredients = self.users[user_id].get('required_ingredients', [])
        
        # Создаем клавиатуру с кнопками
        keyboard = [
            [InlineKeyboardButton("➕ Add required ingredient", callback_data='add_ingredient')],
            [InlineKeyboardButton("➖ Exclude ingredient", callback_data='remove_ingredient')],
            [InlineKeyboardButton("🗑️ Remove specific ingredient from filters", callback_data='delete_specific_ingredient')],
            [InlineKeyboardButton("🗑️ Reset all filters", callback_data='clear_filters')],
            [InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Формируем текст с текущими фильтрами
        filters_text = "⚙️ Recipe filter settings\n\n"
        
        if required_ingredients:
            filters_text += "✅ Required ingredients:\n"
            for ingredient in required_ingredients:
                filters_text += f"• {ingredient}\n"
            filters_text += "\n"
        else:
            filters_text += "✅ Required ingredients: not selected\n\n"
        
        if excluded_ingredients:
            filters_text += "❌ Excluded ingredients:\n"
            for ingredient in excluded_ingredients:
                filters_text += f"• {ingredient}\n"
        else:
            filters_text += "❌ Excluded ingredients: not selected"
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Отправляем новое сообщение с настройками фильтров
        try:
            context = query.bot
            chat_id = query.message.chat_id
            context.send_message(
                chat_id=chat_id,
                text=filters_text,
                reply_markup=reply_markup
            )
        except Exception as e:
            logger.error(f"Error sending filters: {e}")
        
        return FILTERS
    
    def add_ingredient_prompt(self, query, user_id):
        """Запрос на добавление обязательного ингредиента"""
        # Устанавливаем состояние пользователя
        if user_id not in user_data:
            user_data[user_id] = {}
        user_data[user_id]['state'] = ADD_INGREDIENT
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Создаем клавиатуру с кнопкой отмены
        keyboard = [
            [InlineKeyboardButton("❌ Cancel", callback_data='filters')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем сообщение с запросом
        context = query.bot
        chat_id = query.message.chat_id
        context.send_message(
            chat_id=chat_id,
            text="Enter the name of the ingredient that must be present in recipes:",
            reply_markup=reply_markup
        )
    
    def add_ingredient(self, update: Update, context: CallbackContext) -> None:
        """Добавить обязательный ингредиент"""
        user_id = update.effective_user.id
        text = update.message.text.strip()
        
        if not text:
            update.message.reply_text(
                "Please enter the name of the ingredient that must be present in recipes."
            )
            return
        
        # Разделяем ингредиенты по запятым
        ingredients = [ingredient.strip() for ingredient in text.split(',')]
        ingredients = [ingredient for ingredient in ingredients if ingredient]  # Удаляем пустые строки
        
        if not ingredients:
            update.message.reply_text(
                "Please enter the name of the ingredient that must be present in recipes."
            )
            return
            
        if user_id not in self.users:
            self.users[user_id] = {'required_ingredients': [], 'excluded_ingredients': []}
        
        if 'required_ingredients' not in self.users[user_id]:
            self.users[user_id]['required_ingredients'] = []
        
        # Добавляем ингредиенты в список обязательных
        added_ingredients = []
        for ingredient in ingredients:
            if ingredient not in self.users[user_id]['required_ingredients']:
                self.users[user_id]['required_ingredients'].append(ingredient)
                added_ingredients.append(ingredient)
                
                # Проверяем, был ли этот ингредиент в списке исключенных
                if 'excluded_ingredients' in self.users[user_id] and ingredient in self.users[user_id]['excluded_ingredients']:
                    self.users[user_id]['excluded_ingredients'].remove(ingredient)
                    update.message.reply_text(
                        f"⚠️ Ingredient \"{ingredient}\" was removed from the excluded list, as it was added to the required list."
                    )
        
        self.save_users()
        
        # Создаем клавиатуру с кнопками
        keyboard = [
            [InlineKeyboardButton("➕ Add more ingredient", callback_data='add_ingredient')],
            [InlineKeyboardButton("⚙️ Return to settings", callback_data='filters')],
            [InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем сообщение с подтверждением
        if added_ingredients:
            if len(added_ingredients) == 1:
                update.message.reply_text(
                    f"✅ Ingredient \"{added_ingredients[0]}\" added to the required list.\n\n"
                    f"Now only recipes containing this ingredient will be shown in recommendations.",
                    reply_markup=reply_markup
                )
            else:
                ingredients_list = ", ".join([f'"{ingredient}"' for ingredient in added_ingredients])
                update.message.reply_text(
                    f"✅ Ingredients {ingredients_list} added to the required list.\n\n"
                    f"Now only recipes containing these ingredients will be shown in recommendations.",
                    reply_markup=reply_markup
                )
        else:
            update.message.reply_text(
                "All specified ingredients are already added to the required list.",
                reply_markup=reply_markup
            )
        
        # Сбрасываем состояние пользователя
        if user_id in user_data:
            user_data[user_id]['state'] = None
    
    def remove_ingredient_prompt(self, query, user_id):
        """Запрос на исключение ингредиента"""
        # Устанавливаем состояние пользователя
        if user_id not in user_data:
            user_data[user_id] = {}
        user_data[user_id]['state'] = REMOVE_INGREDIENT
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Создаем клавиатуру с кнопкой отмены
        keyboard = [
            [InlineKeyboardButton("❌ Cancel", callback_data='filters')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем сообщение с запросом
        context = query.bot
        chat_id = query.message.chat_id
        context.send_message(
            chat_id=chat_id,
            text="Enter the name of the ingredient that should NOT be present in recipes:",
            reply_markup=reply_markup
        )
    
    def remove_ingredient(self, update: Update, context: CallbackContext) -> None:
        """Исключить ингредиент"""
        user_id = update.effective_user.id
        text = update.message.text.strip()
        
        if not text:
            update.message.reply_text(
                "Please enter the name of the ingredient that should NOT be present in recipes."
            )
            return
        
        # Разделяем ингредиенты по запятым
        ingredients = [ingredient.strip() for ingredient in text.split(',')]
        ingredients = [ingredient for ingredient in ingredients if ingredient]  # Удаляем пустые строки
        
        if not ingredients:
            update.message.reply_text(
                "Please enter the name of the ingredient that should NOT be present in recipes."
            )
            return
            
        if user_id not in self.users:
            self.users[user_id] = {'excluded_ingredients': [], 'required_ingredients': []}
        
        if 'excluded_ingredients' not in self.users[user_id]:
            self.users[user_id]['excluded_ingredients'] = []
        
        # Добавляем ингредиенты в список исключенных
        added_ingredients = []
        for ingredient in ingredients:
            if ingredient not in self.users[user_id]['excluded_ingredients']:
                self.users[user_id]['excluded_ingredients'].append(ingredient)
                added_ingredients.append(ingredient)
                
                # Проверяем, был ли этот ингредиент в списке обязательных
                if 'required_ingredients' in self.users[user_id] and ingredient in self.users[user_id]['required_ingredients']:
                    self.users[user_id]['required_ingredients'].remove(ingredient)
                    update.message.reply_text(
                        f"⚠️ Ingredient \"{ingredient}\" was removed from the required list, as it was added to the excluded list."
                    )
        
        self.save_users()
        
        # Создаем клавиатуру с кнопками
        keyboard = [
            [InlineKeyboardButton("➖ Exclude more ingredient", callback_data='remove_ingredient')],
            [InlineKeyboardButton("⚙️ Return to settings", callback_data='filters')],
            [InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем сообщение с подтверждением
        if added_ingredients:
            if len(added_ingredients) == 1:
                update.message.reply_text(
                    f"❌ Ingredient \"{added_ingredients[0]}\" added to the excluded list.\n\n"
                    f"Now recipes containing this ingredient will not be shown in recommendations.",
                    reply_markup=reply_markup
                )
            else:
                ingredients_list = ", ".join([f'"{ingredient}"' for ingredient in added_ingredients])
                update.message.reply_text(
                    f"❌ Ingredients {ingredients_list} added to the excluded list.\n\n"
                    f"Now recipes containing these ingredients will not be shown in recommendations.",
                    reply_markup=reply_markup
                )
        else:
            update.message.reply_text(
                "All specified ingredients are already added to the excluded list.",
                reply_markup=reply_markup
            )
        
        # Сбрасываем состояние пользователя
        if user_id in user_data:
            user_data[user_id]['state'] = None
    
    def clear_filters(self, query, user_id):
        """Сбросить все фильтры"""
        if user_id in self.users:
            self.users[user_id]['excluded_ingredients'] = []
            self.users[user_id]['required_ingredients'] = []
            self.save_users()
        
        # Показываем обновленные настройки фильтров
        self.show_filters(query, user_id)
    
    def handle_text_message(self, update: Update, context: CallbackContext) -> None:
        """Обработчик текстовых сообщений с учетом состояния пользователя"""
        user_id = update.effective_user.id
        text = update.message.text
        
        # Получаем текущее состояние пользователя
        user_state = user_data.get(user_id, {}).get('state', None)
        
        # Обрабатываем сообщение в зависимости от состояния
        if user_state == ADD_INGREDIENT:
            self.add_ingredient(update, context)
        elif user_state == REMOVE_INGREDIENT:
            self.remove_ingredient(update, context)
        elif user_state == DELETE_INGREDIENT:
            self.delete_specific_ingredient(update, context)
        else:
            # Если нет активного состояния, отправляем сообщение о необходимости использовать команды
            update.message.reply_text(
                "I understand only commands and buttons. Use the /start command to start."
            )
    
    def delete_specific_ingredient_prompt(self, query, user_id):
        """Запрос на удаление конкретного ингредиента из фильтров"""
        # Получаем текущие фильтры пользователя
        excluded_ingredients = self.users[user_id].get('excluded_ingredients', [])
        required_ingredients = self.users[user_id].get('required_ingredients', [])
        
        # Если фильтры пусты, сообщаем об этом
        if not excluded_ingredients and not required_ingredients:
            # Пытаемся удалить предыдущее сообщение
            try:
                query.delete_message()
            except Exception as e:
                logger.error(f"Error deleting message: {e}")
            
            # Создаем клавиатуру с кнопкой возврата к настройкам
            keyboard = [
                [InlineKeyboardButton("⚙️ Return to settings", callback_data='filters')]
            ]
            reply_markup = InlineKeyboardMarkup(keyboard)
            
            # Отправляем сообщение
            context = query.bot
            chat_id = query.message.chat_id
            context.send_message(
                chat_id=chat_id,
                text="You have no active filters. First add filters.",
                reply_markup=reply_markup
            )
            return
        
        # Устанавливаем состояние пользователя
        if user_id not in user_data:
            user_data[user_id] = {}
        user_data[user_id]['state'] = DELETE_INGREDIENT
        
        # Пытаемся удалить предыдущее сообщение
        try:
            query.delete_message()
        except Exception as e:
            logger.error(f"Error deleting message: {e}")
        
        # Составляем список всех ингредиентов в фильтрах
        all_ingredients = []
        if required_ingredients:
            all_ingredients.append("Required ingredients:")
            for ing in required_ingredients:
                all_ingredients.append(f"✅ {ing}")
        
        if excluded_ingredients:
            if all_ingredients:  # Если уже есть обязательные, добавляем пустую строку
                all_ingredients.append("")
            all_ingredients.append("Excluded ingredients:")
            for ing in excluded_ingredients:
                all_ingredients.append(f"❌ {ing}")
        
        # Создаем текст сообщения
        text = "Enter the ingredients to remove from filters (comma separated):\n\n"
        text += "\n".join(all_ingredients)
        
        # Создаем клавиатуру с кнопкой отмены
        keyboard = [
            [InlineKeyboardButton("❌ Cancel", callback_data='filters')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем сообщение с запросом
        context = query.bot
        chat_id = query.message.chat_id
        context.send_message(
            chat_id=chat_id,
            text=text,
            reply_markup=reply_markup
        )
    
    def delete_specific_ingredient(self, update: Update, context: CallbackContext) -> None:
        """Удалить конкретные ингредиенты из фильтров"""
        user_id = update.effective_user.id
        text = update.message.text.strip()
        
        if not text:
            update.message.reply_text(
                "Please enter the names of the ingredients to remove from filters."
            )
            return
        
        # Разделяем ингредиенты по запятым
        ingredients_to_delete = [ingredient.strip() for ingredient in text.split(',')]
        ingredients_to_delete = [ingredient for ingredient in ingredients_to_delete if ingredient]  # Удаляем пустые строки
        
        if not ingredients_to_delete:
            update.message.reply_text(
                "Please enter the names of the ingredients to remove from filters."
            )
            return
        
        if user_id not in self.users:
            self.users[user_id] = {'excluded_ingredients': [], 'required_ingredients': []}
        
        # Получаем текущие фильтры
        excluded_ingredients = self.users[user_id].get('excluded_ingredients', [])
        required_ingredients = self.users[user_id].get('required_ingredients', [])
        
        # Удаляем указанные ингредиенты из обоих списков
        deleted_ingredients = []
        for ingredient in ingredients_to_delete:
            # Проверяем в обязательных ингредиентах
            if ingredient in required_ingredients:
                required_ingredients.remove(ingredient)
                deleted_ingredients.append(f"✅ {ingredient}")
            
            # Проверяем в исключенных ингредиентах
            if ingredient in excluded_ingredients:
                excluded_ingredients.remove(ingredient)
                deleted_ingredients.append(f"❌ {ingredient}")
            
            # Ищем похожие ингредиенты (если ингредиент является частью другого)
            for req_ing in list(required_ingredients):  # Копируем список, чтобы безопасно удалять из оригинала
                if ingredient.lower() in req_ing.lower():
                    required_ingredients.remove(req_ing)
                    deleted_ingredients.append(f"✅ {req_ing}")
            
            for excl_ing in list(excluded_ingredients):  # Копируем список, чтобы безопасно удалять из оригинала
                if ingredient.lower() in excl_ing.lower():
                    excluded_ingredients.remove(excl_ing)
                    deleted_ingredients.append(f"❌ {excl_ing}")
        
        # Сохраняем изменения
        self.users[user_id]['excluded_ingredients'] = excluded_ingredients
        self.users[user_id]['required_ingredients'] = required_ingredients
        self.save_users()
        
        # Создаем клавиатуру с кнопками
        keyboard = [
            [InlineKeyboardButton("🗑️ Remove more ingredient", callback_data='delete_specific_ingredient')],
            [InlineKeyboardButton("⚙️ Return to settings", callback_data='filters')],
            [InlineKeyboardButton("🔙 Back to main menu", callback_data='back_to_main')]
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        
        # Отправляем сообщение с подтверждением
        if deleted_ingredients:
            update.message.reply_text(
                f"🗑️ Removed following ingredients from filters:\n{chr(10).join(deleted_ingredients)}",
                reply_markup=reply_markup
            )
        else:
            update.message.reply_text(
                "Specified ingredients not found in filters.",
                reply_markup=reply_markup
            )
        
        if user_id in user_data:
            user_data[user_id]['state'] = None
    
    def run(self):
        """Запуск бота"""
        # Удаляем webhook перед запуском polling, иначе Telegram
        # отправляет обновления на webhook и polling ничего не получает
        self.updater.bot.delete_webhook()
        logger.info("Webhook deleted, starting polling...")

        self.updater.start_polling(
            drop_pending_updates=True,
            allowed_updates=["message", "callback_query"],
        )

        logger.info("Bot started")

        self.updater.idle()


def main():
    token = os.environ.get("TELEGRAM_TOKEN", "YOUR_TELEGRAM_TOKEN")
    
    data_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "processed_data")
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 
                              "logs/food_recommendations/checkpoint_True_42.ckpt")
    
    bot = RecipeRecommenderBot(token, data_path, model_path)
    bot.run()


if __name__ == '__main__':
    main() 