import json
import os
import time
import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()

client = boto3.client(
    "bedrock-runtime",
    region_name=os.getenv("AWS_REGION"),
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    config=Config(retries={"mode": "adaptive", "max_attempts": 10}),
)


def call_with_backoff(operation, **kwargs):
    """Retry Bedrock throttling with exponential backoff."""
    for attempt in range(5):
        try:
            return operation(**kwargs)
        except ClientError as error:
            error_code = error.response.get("Error", {}).get("Code")
            if error_code not in {"ThrottlingException", "TooManyRequestsException"} or attempt == 4:
                raise
            delay = 2 ** attempt
            print(f"Bedrock throttled; retrying in {delay}s...")
            time.sleep(delay)

# Test:1 Amazon Titan Embeddings

# Test 1: Amazon Titan Embeddings
embedding_response = call_with_backoff(
    client.invoke_model,
    modelId=os.getenv("BEDROCK_EMBED_MODEL"),
    body=json.dumps({
        "inputText": "Hello Amazon Bedrock",
        "dimensions": 1024,
        "normalize": True
    }),
    contentType="application/json",
    accept="application/json"
)

embedding_data = json.loads(
    embedding_response["body"].read()
)

print("Embedding dimension:", len(embedding_data["embedding"]))

# Test 2: Amazon Nova Lite
chat_response = call_with_backoff(
    client.converse,
    modelId=os.getenv("BEDROCK_CHAT_MODEL"),
    messages=[
        {
            "role": "user",
            "content": [
                {"text": "Explain RAG in one sentence."}
            ]
        }
    ],
    inferenceConfig={"maxTokens": 200}
)

print(
    "Nova Response:",
    chat_response["output"]["message"]["content"][0]["text"]
)