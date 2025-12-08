from pathlib import Path
import sys

ROOT_DIR = Path(__file__).parent.parent
sys.path.append(str(ROOT_DIR))

import os
import json
import requests
from google import genai
from dotenv import load_dotenv
from config.config import Config


load_dotenv()


class CommentsRetriever:
    def __init__(self) -> None:
        self.comments = []

    def fetch(self, api_key: str, video_ids: str) -> None:
        url = "https://www.googleapis.com/youtube/v3/commentThreads"
        
        for video_id in video_ids:
            next_page_token = None
            while True:
                params = {
                    "part": "snippet",
                    "videoId": video_id,
                    "maxResults": 100,
                    "key": api_key,
                }
                if next_page_token:
                    params["pageToken"] = next_page_token

                response = requests.get(url, params=params).json()
                for item in response.get("items", []):
                    snippet = item["snippet"]["topLevelComment"]["snippet"]
                    self.comments.append(
                        {
                            "text": snippet["textOriginal"],
                        }
                    )

                next_page_token = response.get("nextPageToken")
                if not next_page_token:
                    break

    def get_comments(self) -> str:
        return "\n".join([c["text"] for c in self.comments])


class CommentsLabeler:
    def __init__(self, api_key: str) -> None:
        self.client = genai.Client(api_key=api_key)
    
    def classify(self, comment_texts: str) -> str:
        prompt = f"""
        Classify the following YouTube comments.

        Comments:
        {comment_texts}

        Rules:
        - label 1 = related to online gambling (judi online)
        - label 0 = NOT related to online gambling (judi online)
        - comment text must match exactly as provided
        - Return ONLY valid JSON in the following structure:
        [
        {{"comment": "<comment text>", "label": 0}},
        {{"comment": "<comment text>", "label": 1}},
        ]
        """
        
        try:
            response = self.client.models.generate_content(
                model="gemini-2.5-flash", 
                contents=prompt
            )
            return response
        except Exception as e:
            raise


def export_json(labeled_comments: str, output_path: str) -> None:
    json_string = labeled_comments.text.replace("```json", "").replace("```", "")
    formatted_response = json.loads(json_string)
    
    with open(file=output_path, mode="w", encoding="utf-8") as f:
        json.dump(formatted_response, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    comment_retriever = CommentsRetriever()
    comment_retriever.fetch(os.getenv("YOUTUBE_API_KEY"), ["I6_HHdD2CDo", "04DJAHIe1VY"])   # YouTube @KelvinGaming
    comment_texts = comment_retriever.get_comments()
    
    labeled_comments = CommentsLabeler(os.getenv("YOUTUBE_API_KEY"))
    labeled_comments.classify(comment_texts)
    
    export_json(labeled_comments, Config.RAW_JSON_DATASET_PATH)
