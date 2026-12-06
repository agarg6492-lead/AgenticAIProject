"""
evaluators.py

LangSmith evaluators.
"""
import json

from langsmith import Client

from app import generate_prompt_langsmith

from tools import semantic_similarity_score


client = Client()


# ==========================
# Create Dataset From JSON
# ==========================

DATASET_NAME = "story_prompt_dataset_v100"

try:
    dataset = client.create_dataset(
        dataset_name=DATASET_NAME
    )
except Exception:
    dataset = client.read_dataset(
        dataset_name=DATASET_NAME
    )


with open(
    "datasets/expected_output_langsmith.json",
    "r",
    encoding="utf-8"
) as f:

    examples = json.load(f)


for item in examples:

    try:

        client.create_example(

            inputs=item["inputs"],

            outputs=item["outputs"],

            dataset_id=dataset.id

        )

    except Exception:
        pass


# ==========================
# Target Function
# ==========================

def target(inputs):

    result = generate_prompt_langsmith(inputs["image_path"])
    #print (result)

    return {
        "answer":result["image_prompt"],
        "token_usage":result.get("token_usage",{})
    }


# ==========================
# Prompt Similarity Evaluator
# ==========================

def prompt_similarity(run,example):
    expected_prompt = (example.outputs["answer"])
    actual_prompt = (run.outputs["answer"])
    score = semantic_similarity_score(
        expected_prompt,
        actual_prompt
    )
    return {
        "key":"prompt_similarity",
        "score":float(score)
    }


# ==========================
# Token Usage Evaluator
# ==========================

def token_usage_evaluator(run,example):

    expected_tokens = (
        example.outputs
        .get("token_usage",{})
        .get("total_tokens",0)
    )

    actual_tokens = (
        run.outputs
        .get("token_usage",{})
        .get("total_tokens",0)
    )

    difference = abs(actual_tokens - expected_tokens)

    return {
        "key":"token_difference",
        "score":difference
    }


# ==========================
# Latency Evaluator
# ==========================

def latency_evaluator(run,example):

    duration = (run.end_time - run.start_time)

    return {
        "key":"latency_seconds",
        "score":duration.total_seconds()
    }


# ==========================
# Run Evaluation
# ==========================

experiment_results = client.evaluate(

    target,

    data=DATASET_NAME,

    evaluators=[

        prompt_similarity,

        token_usage_evaluator,

        latency_evaluator

    ],

    experiment_prefix=
        "story_prompt_eval"
)

print(experiment_results)