import numpy as np


def shuffle(data, seed=17, user_id='user_id', item_id='item_id'):
    """Shuffle user sequences."""

    np.random.seed(seed)
    shuffled_data = data.copy()
    shuffled_data[item_id] = data.groupby(user_id)[item_id].transform(np.random.permutation)
    shuffled_data.reset_index(drop=True, inplace=True)

    return shuffled_data


def remove_last_item(data, user_id="user_id", timestamp="timestamp"):
    """Remove last item from each user sequence, keeping all columns."""
    return (
        data.sort_values(timestamp, kind="stable")
        .groupby(user_id)
        .apply(lambda x: x.iloc[:-1])
        .reset_index(drop=True)
    )


def get_last_item(data, user_id="user_id", timestamp="timestamp"):
    """Get last item from each user sequence, keeping all columns."""
    return (
        data.sort_values(timestamp, kind="stable")
        .groupby(user_id)
        .tail(1)
        .reset_index(drop=True)
    )


def mask_last_item(data, user_id="user_id", timestamp="timestamp", mask_column="item_id", mask_value=-1):
    """
    Mask the last item in a specified column for each user sequence, keeping all columns.

    Args:
        data (pd.DataFrame): Input DataFrame.
        user_id (str): Column name for user IDs.
        timestamp (str): Column name for timestamps.
        mask_column (str): Column name to be masked.
        mask_value: Value to use as a mask for the last item.

    Returns:
        pd.DataFrame: DataFrame with the last item in `mask_column` replaced by `mask_value`.
    """
    data = data.sort_values(timestamp, kind="stable")
    masked_data = data.groupby(user_id).apply(
        lambda x: x.assign(
            **{mask_column: x[mask_column].mask(x.index == x.index[-1], mask_value)}
        )
    )
    return masked_data.reset_index(drop=True)
