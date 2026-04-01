import os
import sys
import pandas as pd
import numpy as np
from collections import Counter
from typing import Dict, List, Set

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from source.metrics import Evaluator
from source.preprocessing.preparation import get_last_item


class PopularRecommender:
    def __init__(self, config: dict):
        """
        Initialize the Popular Recommender.
        
        Args:
            config (dict): Configuration dictionary containing:
                - dataset_name: Name of the dataset
                - data_path: Path to the data directory
                - time_col: Name of the timestamp column
                - random_state: Random seed for reproducibility
                - top_k: Number of recommendations to generate
        """
        self.config = config
        self.popular_items = None
        
    def load_data(self) -> tuple:
        """
        Load train, validation and test datasets.
        
        Returns:
            tuple: (train_df, validation_df, test_df)
        """
        dataset_name = self.config["dataset_name"]
        data_path = self.config["data_path"]
        
        train = pd.read_csv(os.path.join(data_path, f"train_{dataset_name}.csv"))
        validation = pd.read_csv(os.path.join(data_path, f"validation_{dataset_name}.csv"))
        test = pd.read_csv(os.path.join(data_path, f"test_{dataset_name}.csv"))
        
        train['item_id'] += 1
        validation['item_id'] += 1
        test['item_id'] += 1
        
        return train, validation, test
    
    def get_popular_items(self, df: pd.DataFrame) -> List[int]:
        """
        Get the top k most popular items from the dataset.
        
        Args:
            df (pd.DataFrame): Training dataset
            
        Returns:
            List[int]: List of top k popular item IDs
        """
        item_counts = Counter(df['item_id'])
        popular_items = [item for item, _ in item_counts.most_common(self.config["top_k"])]
        self.popular_items = popular_items
        return popular_items
    
    def create_recommendations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create recommendations using the most popular items for each user.
        
        Args:
            df (pd.DataFrame): Dataset to create recommendations for
            
        Returns:
            pd.DataFrame: DataFrame with columns [user_id, item_id, prediction]
        """
        if self.popular_items is None:
            raise ValueError("Popular items not initialized. Call get_popular_items first.")
            
        users = df['user_id'].unique()
        
        recommendations = []
        for user in users:
            seen_items = set(df[df['user_id'] == user]['item_id'])
            
            user_recommendations = [item for item in self.popular_items if item not in seen_items]
            
            if len(user_recommendations) < self.config["top_k"]:
                remaining = self.config["top_k"] - len(user_recommendations)
                user_recommendations.extend(self.popular_items[:remaining])
            
            for rank, item in enumerate(user_recommendations[:self.config["top_k"]]):
                recommendations.append({
                    'user_id': user,
                    'item_id': item,
                    'prediction': 1.0 / (rank + 1)  # Higher rank = higher prediction score
                })
        
        return pd.DataFrame(recommendations)
    
    def evaluate(self, recommendations: pd.DataFrame, last_items: pd.DataFrame) -> dict:
        """
        Evaluate recommendations using standard metrics.
        
        Args:
            recommendations (pd.DataFrame): DataFrame with columns [user_id, item_id, prediction]
            last_items (pd.DataFrame): DataFrame containing the last items for each user
            
        Returns:
            dict: Dictionary containing evaluation metrics
        """
        evaluator = Evaluator(top_k=[self.config["top_k"]])
        metrics = evaluator.compute_metrics(last_items, recommendations)
        return {k.replace("@", "_"): v for k, v in metrics.items()}


def main():
    config = {
        "dataset_name": "food_recommendations",
        "data_path": "../processed_data",
        "time_col": "timestamp",
        "random_state": 42,
        "top_k": 10
    }
    
    recommender = PopularRecommender(config)
    
    train, validation, test = recommender.load_data()
    
    popular_items = recommender.get_popular_items(train)
    print(f"Top {config['top_k']} popular items:", popular_items)
    
    val_recommendations = recommender.create_recommendations(validation)
    val_last_items = get_last_item(validation, timestamp=config["time_col"])
    val_metrics = recommender.evaluate(val_recommendations, val_last_items)
    
    print("\nValidation Metrics:")
    for key, value in val_metrics.items():
        print(f"{key}: {value}")
    
    test_recommendations = recommender.create_recommendations(test)
    test_last_items = get_last_item(test, timestamp=config["time_col"])
    test_metrics = recommender.evaluate(test_recommendations, test_last_items)
    
    print("\nTest Metrics:")
    for key, value in test_metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main() 