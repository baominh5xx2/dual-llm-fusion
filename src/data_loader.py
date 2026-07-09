"""
Data loading utilities for different Vietnamese NLI datasets
"""
import pandas as pd
from datasets import load_dataset, Dataset
from pathlib import Path
from typing import Dict, Tuple
from src.config import DATASET_PATHS, LABEL_MAPS


def load_vianli() -> Tuple[Dataset, Dataset, Dataset]:
    """Load ViANLI dataset from HuggingFace"""
    dataset = load_dataset("uitnlp/ViANLI")
    return dataset["train"], dataset["validation"], dataset["test"]


def load_csv_dataset(dataset_name: str) -> Tuple[Dataset, Dataset, Dataset]:
    """Load dataset from CSV files"""
    base_path = DATASET_PATHS[dataset_name]
    
    train_df = pd.read_csv(base_path / "train.csv")
    val_df = pd.read_csv(base_path / "dev.csv")
    test_df = pd.read_csv(base_path / "test.csv")
    
    train_data = Dataset.from_pandas(train_df)
    val_data = Dataset.from_pandas(val_df)
    test_data = Dataset.from_pandas(test_df)
    
    return train_data, val_data, test_data


def load_dataset_by_name(dataset_name: str) -> Tuple[Dataset, Dataset, Dataset]:
    """
    Load dataset by name
    
    Args:
        dataset_name: One of ['vianli', 'vinli', 'vimednli', 'vlsp2021', 'mock']
    
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    if dataset_name == "vianli":
        return load_vianli()
    elif dataset_name in ["vinli", "vimednli", "vlsp2021", "mock"]:
        return load_csv_dataset(dataset_name)
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}. Choose from ['vianli', 'vinli', 'vimednli', 'vlsp2021', 'mock']")


def get_label_map(dataset_name: str) -> Dict[str, int]:
    """Get label mapping for a dataset"""
    return LABEL_MAPS.get(dataset_name, {"entailment": 0, "neutral": 1, "contradiction": 2})

