"""
Metrics.
"""

from recommenders.evaluation import python_evaluation
from tensorboard.backend.event_processing import event_accumulator
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import mlflow
import os


DEFAULT_METRICS = ['map_at_k', 'ndcg_at_k', 'recall_at_k', 'precision_at_k']
DEFAULT_METRICS_BEYOND_ACCURACY = ['catalog_coverage', 'distributional_coverage', 'novelty']

METRIC_NAMES = {
    'map_at_k': 'map',
    'ndcg_at_k': 'ndcg',
    'recall_at_k': 'recall',
    'precision_at_k': 'precision',
    'catalog_coverage': 'coverage',
    'distributional_coverage': 'entropy'
}


class Evaluator:
    """Class for computing recommendation metrics."""

    def __init__(self, metrics=DEFAULT_METRICS,
                 metrics_beyond_accuracy=DEFAULT_METRICS_BEYOND_ACCURACY,
                 top_k=[10], col_user='user_id', col_item='item_id',
                 col_prediction='prediction', col_rating='rating'):

        self.metrics = metrics
        self.metrics_beyond_accuracy = metrics_beyond_accuracy
        self.top_k = top_k
        self.col_user = col_user
        self.col_item = col_item
        self.col_prediction = col_prediction
        self.col_rating = col_rating

    def compute_metrics(self, test, recs, train=None):
        """Compute all metrics.

        Args:
            test (pd.DataFrame): Dataframe with test data.
            recs (pd.DataFrame): Dataframe with recommendations.
            train (pd.DataFrame): Dataframe with train data.
            
        Returns:
            Cosine similarity
        """

        if not hasattr(test, 'rating'):
            test = test.assign(rating=1)

        result = {}
        for k in self.top_k:
            for metric in self.metrics:
                metric_obj = getattr(python_evaluation, metric)
                metric_name = METRIC_NAMES.get(metric) or metric
                result[f'{metric_name}@{k}'] = metric_obj(
                    test, recs,  k=k, col_user=self.col_user, col_item=self.col_item,
                    col_prediction=self.col_prediction, col_rating=self.col_rating)
            if train is not None:
                for metric in self.metrics_beyond_accuracy:
                    metric_obj = getattr(python_evaluation, metric)
                    metric_name = METRIC_NAMES.get(metric) or metric
                    try:
                        result[f'{metric_name}@{k}'] = metric_obj(
                            train, recs, col_user=self.col_user, col_item=self.col_item)
                    except:
                        pass

        return result


def metrics_on_best_epoch(version, method, log_dir):
    """
    Retrieve and display the performance metrics at the best epoch from a set of TensorBoard logs
    Print and return metrics from the best epoch, determined by the highest 'val_ndcg' value

    Args:
        version (str): directory name for the run logs
        method (str): Time embedding method used by the model
        log_dir (str): Base directory of log files

    Returns:
        tuple:
            event_accumulator.EventAccumulator: For direct log inspection
            dict: Dictionary of best epoch metrics and related information
    """
    log_dir = log_dir
    experiment_name = f"model_{method}_experiment" #f"model_{method}_{dataset_name}_experiment"
    event_file_path = os.path.join(log_dir, experiment_name, version) #<-----DONT FORGET to specify the version
    ea = event_accumulator.EventAccumulator(event_file_path)
    ea.Reload()

    events = ea.Scalars('val_ndcg')
    max_index, max_event = max(enumerate(events), key=lambda x: x[1].value)

    print('Best metrics on epoch: ', max_index + 1)
    metrics = {"time_method": method, "best_epoch": max_index}
    for i in ea.Tags()["scalars"]:
        if i == "epoch" or i == 'train_loss_step':
            continue
        events = ea.Scalars(i)
        max_value = events[max_index].value  
        metrics[i] = events[max_index].value
        print(f"{i:<16} = {max_value:>3.6f}")

    return ea, metrics


def plot_tensorboard_metric_by_epoch(metric_name, title, ylabel, ea):
    """Plots metrics by epoch from TensorBoard
    
    Args:
        metric_name (str): Name of the metric to plot.
        title (str): Plot title.
        ylabel (str): Y-axis label (e.g. 'Loss', 'Accuracy').
        ea (event_accumulator.EventAccumulator): Object holding log data.

    Returns:
        None: Displays the plot.
    """
    events = ea.Scalars(metric_name)
    
    steps = [e.step for e in events]
    epochs = list(range(1, len(events) + 1))
    values = [e.value for e in events]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, values, marker='o', label=metric_name)
    plt.title(title)
    plt.xlabel("Epochs")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid()
    plt.show()


def get_experiment_runs(tracking_uri, experiment_name):
    """makes dataframe from table from mlflow

    Args:
        tracking_uri (str): tracking_uri from mlflow
        experiment_name (str): name of the experiment

    Returns:
        pd.DataFrame: results DataFrame of experiment
    """
    client = mlflow.client.MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    runs = client.search_runs(experiment_ids=[experiment.experiment_id])    
                        
    run_table = []
    for run in runs:
        metrics = {name: np.round(value, 3) for name, value in run.data.metrics.items()}
        run_info = pd.Series({'name': run.info.run_name,
                              'path': run.info.artifact_uri,
                              'metrics': metrics,
                              'params': run.data.params})
        run_table.append(run_info)
    run_table = pd.DataFrame(run_table)

    metrics_df = run_table['metrics'].apply(pd.Series)
    params_df = run_table['params'].apply(pd.Series)
    run_table = run_table.join(params_df)
    run_table = run_table.join(metrics_df)

    run_table = run_table.drop(columns=['metrics', 'params']) 
                        
    return run_table
