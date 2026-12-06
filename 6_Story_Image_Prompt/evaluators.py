"""
evaluators.py

LangSmith evaluators.
"""

from sentence_transformers import (SentenceTransformer)
import json
import time
from app import generate_prompt
import numpy as np
from tools import (semantic_similarity_score)

#Load expected output from dataset json file
with open(
    "datasets/expected_outputs.json"
) as f:

    dataset = json.load(f)

for item in dataset:

    image_path = item["image_path"]
    expected_prompt = item["expected_prompt"]

    #store start time
    start = time.time()

    #Call the prompt generation method for actual output
    result = generate_prompt(
        image_path
    )

    end = time.time()

    actual_prompt = result[
        "image_prompt"
    ]

    similarity = (
        semantic_similarity_score(
            expected_prompt,
            actual_prompt
        )
        )

    token_usage = result.get(
        "token_usage",
        {}
    )

    latency = end - start
    print("\n==========")

    print(
        "Image:",
        image_path
    )

    print(
        "Semantic Similarity:",
        similarity
    )

    print(
        "Latency:",
        latency
    )

    print(
        "Token Usage:",
        token_usage
    )

    print("==========\n")