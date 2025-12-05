from typing import Tuple
import json
import pandas as pd
from utils.logger import logger


class DataLoader:
    @staticmethod
    def info_data(df: pd.DataFrame) -> Tuple[int, int, int, int]:
        rows, cols = df.shape
        duplicates = df.duplicated(subset="comment").sum()
        missings = df.isna().sum().sum()

        logger(f"Dataset loaded with size: {rows}x{cols}, duplicates: {duplicates}, missings: {missings}", 'INFO')
        return rows, cols, duplicates, missings


    @classmethod
    def load_data(cls, file_path: str) -> pd.DataFrame:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                json_file = json.load(f)
            df = pd.DataFrame(json_file)
            
            cls.info_data(df)
            
            logger(f"Dataset loaded from: {file_path}.", 'INFO')
            return df

        except Exception as e:
            logger(f"Failed to load dataset: {e}.", 'ERROR')
            raise RuntimeError(f"Failed to load dataset: {e}")
