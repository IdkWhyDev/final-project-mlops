import re
import pandas as pd
import unicodedata
from utils.logger import logger


class DataCleaner:
    @staticmethod
    def normalize_comment(text: str) -> str:
        text = text.strip()
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"\s{2,}", " ", text)
        text = re.sub(r"\n\s*\n+", "\n", text)
        return text.lower()


    @classmethod
    def clean_dataset(cls, df: pd.DataFrame) -> pd.DataFrame:
        df["comment"] = df["comment"].astype(str)
        df["label"] = df["label"].astype(int)

        df.drop_duplicates(subset="comment", inplace=True)
        
        df["comment"] = df["comment"].apply(cls.normalize_comment)
        
        logger("Dataset cleaned.", "INFO")
        return df
