"""
app.py

Entry point.
"""

from workflow import (build_graph)

from models import (StoryState)

#from PIL import Image
import base64


def load_image_as_base64(
    image_path: str
):

    with open(image_path, "rb") as file:
        return (
            base64
            .b64encode(
                file.read()
            )
            .decode("utf-8")
        )


workflow = build_graph()

def generate_prompt(image_path: str):

    image_b64 = load_image_as_base64(image_path)

    state: StoryState = {
        "image_b64": image_b64
    }

    result = workflow.invoke(
        state
    )

    return {
        "story_name":
            result["story_name"],

        "image_prompt":
            result["image_prompt"],

        "approved":
            result["approved"],

        "token_usage":
            result.get(
                "token_usage",
                {}
            )
    }


def generate_prompt_langsmith(image_path: str):

    image_b64 = load_image_as_base64(image_path)

    state: StoryState = {
        "image_b64": image_b64
    }

    result = workflow.invoke(
        state
    )
    return result

#generate_prompt("sample_story.jpg")



# run_outputs = {
#     "answer": result["image_prompt"],
#     "story_summary": result["story_summary"],
#     "token_usage": result.get(
#         "token_usage",
#         {}
#     )
# }

