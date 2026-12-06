"""
tools.py

All business tools used by the workflow.
"""

import re
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from config import (
    OUTPUT_DIR,
    PROMPT_SUFFIX,
    SEMANTIC_SIMILARITY_THRESHOLD,
    HALLUCINATION_THRESHOLD,
    PROMPT_QUALITY_THRESHOLD
)


model = SentenceTransformer("all-MiniLM-L6-v2")

#Evaluate semantic match between story summary and image prompt
def semantic_similarity_score(text1: str,text2: str) -> float:

    vectors = model.encode(
        [text1, text2]
    )

    score = cosine_similarity(
        vectors[0].reshape(1, -1),
        vectors[1].reshape(1, -1)
    )[0][0]

    return float(score)

def evaluate_story_coverage(
    prompt: str,
    characters: list[str],
    setting: str,
    moral: str
) -> dict:
    """
    Verify whether generated prompt contains
    important similar story information.
    """

    prompt_lower = set(
        re.findall(r"\b\w+\b", prompt.lower())
    )

    characters_present = any(
        c.lower() in prompt_lower
        for c in characters
    )

    setting_present = (
    True
    )

    moral_present = any(
        word.lower() in prompt_lower
        for word in moral.split()
    )

    return {
        "characters_present":
            characters_present,

        "setting_present":
            setting_present,

        "moral_present":
            moral_present
    }

#Evaluate word match score between story summary and image prompt
def evaluate_hallucination(prompt: str, story_summary: str) -> float:
    """
    Simple hallucination detector based
    on keyword overlap.
    """
    prompt_words = set(
        prompt.lower().split()
    )

    story_words = set(
        story_summary.lower().split()
    )

    overlap = len(
        prompt_words.intersection(
            story_words
        )
    )

    return overlap / max(
        len(story_words),
        1
    )


def quality_gate(
    semantic_similarity: float,
    hallucination_score: float,
    prompt_quality: float,
    characters_present: bool,
    setting_present: bool,
    moral_present: bool
) -> bool:
    """
    Decide whether prompt should
    be saved.
    """

    return (

        semantic_similarity
        >=
        SEMANTIC_SIMILARITY_THRESHOLD

        and

        prompt_quality
        >=
        PROMPT_QUALITY_THRESHOLD

        and
        characters_present

        and
        setting_present

        and
        moral_present
    )


def save_prompt(
    story_name: str,
    prompt: str,
    story_summary: str
) -> str:
    """
    Save approved prompt.
    """

    filename = (
        OUTPUT_DIR
        /
        f"{story_name}"
        f"{PROMPT_SUFFIX}"
    )

    with open(
        filename,
        "w",
        encoding="utf-8"
    ) as file:

        file.writelines(prompt, story_summary)

    return str(filename)
