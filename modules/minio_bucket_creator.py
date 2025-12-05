from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR))

import boto3


class BuckerCreator:
    def __init__(self, aws_access_key_id: str, aws_secret_access_key: str) -> None:
        self.s3 = boto3.client("s3", 
                               endpoint_url="http://localhost:9000",    # 9000 for API and 9001 for WebUI
                               aws_access_key_id=aws_access_key_id, 
                               aws_secret_access_key=aws_secret_access_key)
    
    def create_bucket_if_not_exists(self) -> None:
        response = self.s3.list_buckets()
        bucket_names = [b['Name'] for b in response["Buckets"]]
        if "mlflow" not in bucket_names:
            self.s3.create_bucket(Bucket="mlflow")
        

if __name__ == "__main__":
    bucket_creator = BuckerCreator("admin", "password123")
    bucket_creator.create_bucket_if_not_exists()
