import sys
import os
import pandas as pd
import numpy as np

sys.path.append('../')
from source.preprocessing.preprocessing import process_and_split_data

user_course_df = pd.read_csv("../MealRec+H/meta_data/user_course.csv")
user_course_df_proc = user_course_df.copy()


user_course_df_proc['dateLastModified'] = (
    user_course_df_proc['dateLastModified']
    .str.replace('"', '', regex=False)
    .str.replace('\n', '', regex=False)
)

user_course_df_proc['dateLastModified'] = pd.to_datetime(
    user_course_df_proc['dateLastModified'],
    errors='coerce'
)

user_course_df_proc['dateLastModified'] = (
    user_course_df_proc['dateLastModified']
    .astype('int64')  # наносекунды
    // 10**9            # -> секунды
)

output_dir = "../processed_data"
os.makedirs(output_dir, exist_ok=True)


mask = user_course_df_proc['dateLastModified'] >= 0
user_course_df_proc = user_course_df_proc[mask].copy()
process_and_split_data(
    data=user_course_df_proc,
    dataset_name="food_recommendations",
    output_path=output_dir,
    user_id="user_id",
    item_id="course_id",
    timestamp_col="dateLastModified",
    item_min_count=5,  # Минимум взаимодействий на курс
    min_len=5          # Минимальная длина сессии пользователя
)

print("Data processing complete. Files saved in:", output_dir)