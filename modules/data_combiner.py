from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR))

import csv
import json
from config.config import Config


class DatasetMerger:
    def __init__(self, csv_paths, json_path) -> None:
        self.__csv_paths = csv_paths
        self.__json_path = json_path

        self.data = []
        
        self.__load_csv()
        self.__load_json()


    def __load_csv(self) -> None:
        for path in self.__csv_paths:
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    c = row.get("komentar", "")
                    l = row.get("label", "")
                    self.data.append({"comment": c, "label": l})


    def __load_json(self) -> None:
        with open(self.__json_path, "r", encoding="utf-8") as f:
            scrapped = json.load(f)
        self.data.extend(scrapped)


    def save_output(self, output_path: str) -> None:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    merger = DatasetMerger(Config.RAW_CSV_DATASET_PATH, Config.RAW_JSON_DATASET_PATH)
    merger.save_output(Config.RAW_COMBINED_JSON_DATASET_PATH)
