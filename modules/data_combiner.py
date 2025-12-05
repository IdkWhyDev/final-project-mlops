from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR))

import csv
import json
from config.config import Config


class DatasetMerger:
    def __init__(self, csv_paths, scrapped_json_path, output_path):
        self.csv_paths = csv_paths
        self.scrapped_json_path = scrapped_json_path
        self.output_path = output_path
        self.data = []

    def load_from_csv(self):
        for path in self.csv_paths:
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    c = row.get("komentar", "")
                    l = row.get("label", "")
                    self.data.append({"comment": c, "label": l})

    def load_scrapped_json(self):
        with open(self.scrapped_json_path, "r", encoding="utf-8") as f:
            scrapped = json.load(f)
        self.data.extend(scrapped)

    def save_output(self):
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=4)

    def run(self):
        self.load_from_csv()
        self.load_scrapped_json()
        self.save_output()
        return self.data


if __name__ == "__main__":
    merger = DatasetMerger(Config.CSV_PATHS, Config.SCRAPPED_JSON, Config.OUTPUT_JSON)
    result = merger.run()
