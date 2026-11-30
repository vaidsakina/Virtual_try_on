import os
import uuid
import json
import shutil
import tempfile

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from gradio_client import Client, handle_file
from google import genai
from google.genai import types

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

# ---------------------------------------
# CONFIGURATION
# ---------------------------------------

HF_TOKEN = os.getenv("HF_TOKEN")
HF_SPACE_ID = os.getenv("HF_SPACE_ID")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

GENERATED_FOLDER = os.path.join(
    app.static_folder, "generated"
)
os.makedirs(GENERATED_FOLDER, exist_ok=True)

CATEGORIES = {
    "tops": "a top",
    "bottoms": "a pair of pants or skirt",
    "one-pieces": "a dress or jumpsuit"
}


# ---------------------------------------
# HOME
# ---------------------------------------

@app.route("/")
def home():
    return render_template("virtual_try_on.html")


# ---------------------------------------
# IMAGE VALIDATION
# ---------------------------------------

def save_uploaded_image(uploaded_file):

    temp_path = None

    try:
        uploaded_file.stream.seek(0)
        image = Image.open(uploaded_file.stream)
        image.verify()

        uploaded_file.stream.seek(0)
        image = Image.open(uploaded_file.stream)

        if image.format not in ("JPEG", "PNG"):
            raise ValueError(
                "Only JPG and PNG images are allowed."
            )

        extension = ".jpg" if image.format == "JPEG" else ".png"

        uploaded_file.stream.seek(0)

        temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        )

        temp_path = temp.name
        shutil.copyfileobj(uploaded_file.stream, temp)
        temp.close()

        return temp_path

    except (UnidentifiedImageError, OSError):
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        raise ValueError(
            "Invalid image. Please upload a valid JPG or PNG."
        )

    except Exception:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def get_mime_type(path):
    return "image/png" if path.lower().endswith(".png") else "image/jpeg"


# ---------------------------------------
# GEMINI IMAGE ANALYSIS
# ---------------------------------------

def analyze_images(person_path, clothing_path, selected_category):

    if not GEMINI_API_KEY:
        raise RuntimeError("Gemini API key is not configured.")

    gemini = genai.Client(api_key=GEMINI_API_KEY)

    with open(person_path, "rb") as file:
        person_bytes = file.read()

    with open(clothing_path, "rb") as file:
        clothing_bytes = file.read()

    prompt = f"""
You are a visual classification system for a virtual try-on app.

IMAGE 1: A person wearing their current outfit.
IMAGE 2: One garment the person wants to try on.

The user's selected category is: {selected_category}

Inspect the two images independently.

Return ONLY valid JSON in this structure:

{{
  "person_outfit_type": "one_piece",
  "garment_category": "tops",
  "garment_description": "blue short sleeve shirt"
}}

Allowed person_outfit_type:
- one_piece
- separates
- unclear

Allowed garment_category:
- tops
- bottoms
- one-pieces
- unclear

Rules:
- one_piece means a connected dress, jumpsuit, romper,
  or similar upper-and-lower-body garment.
- separates means clearly separate top and bottom clothing.
- tops include shirts, blouses, T-shirts, jackets and sweaters.
- bottoms include trousers, jeans, shorts and skirts.
- one-pieces include dresses, jumpsuits and rompers.
- Do not confuse a long top with a dress.
- Do not infer hidden clothing.
- If the image is unclear, return unclear.
- Do not use the selected category to determine the actual
  garment category.
- Describe only visible features.
"""

    response = gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_text(text=prompt),
            types.Part.from_bytes(
                data=person_bytes,
                mime_type=get_mime_type(person_path)
            ),
            types.Part.from_bytes(
                data=clothing_bytes,
                mime_type=get_mime_type(clothing_path)
            )
        ],
        config={
            "response_mime_type": "application/json"
        }
    )

    if not response.text:
        raise RuntimeError("Gemini returned an empty response.")

    try:
        data = json.loads(response.text)
    except json.JSONDecodeError:
        raise RuntimeError("Gemini returned invalid JSON.")

    person_type = data.get("person_outfit_type")
    garment_type = data.get("garment_category")

    if person_type not in ("one_piece", "separates", "unclear"):
        raise ValueError("Could not identify the person's outfit.")

    if garment_type not in ("tops", "bottoms", "one-pieces", "unclear"):
        raise ValueError("Could not identify the uploaded garment.")

    if person_type == "unclear":
        raise ValueError(
            "Your existing outfit is unclear. Please upload "
            "a clear, full-body photograph."
        )

    if garment_type == "unclear":
        raise ValueError(
            "The uploaded garment is unclear. Please upload "
            "a clear image of one garment."
        )

    if garment_type != selected_category:
        raise ValueError(
            f"The uploaded garment appears to be {garment_type}, "
            f"but you selected {selected_category}. "
            "Please select the correct category."
        )

    if (
        person_type == "one_piece"
        and selected_category in ("tops", "bottoms")
    ):
        raise ValueError(
            "Your photo shows a one-piece outfit. To try on "
            "a separate top or bottom, please upload a photo "
            "wearing separate top and bottom clothing."
        )

    description = data.get("garment_description", "")

    if not isinstance(description, str):
        description = ""

    description = description.strip()

    if not description:
        description = CATEGORIES[selected_category]

    return {
        "person_outfit_type": person_type,
        "garment_category": garment_type,
        "garment_description": description
    }


# ---------------------------------------
# TRY-ON API
# ---------------------------------------

@app.route("/api/try-on", methods=["POST"])
def try_on():

    person = request.files.get("person_photo")
    clothing = request.files.get("clothing_photo")
    category = request.form.get("category", "").strip()

    if not person or not clothing:
        return jsonify({
            "success": False,
            "error": "Please upload both images."
        }), 400

    if category not in CATEGORIES:
        return jsonify({
            "success": False,
            "error": "Please select a valid garment category."
        }), 400

    if not HF_TOKEN or not HF_SPACE_ID:
        return jsonify({
            "success": False,
            "error": "Hugging Face configuration is missing."
        }), 500

    if not GEMINI_API_KEY:
        return jsonify({
            "success": False,
            "error": "Gemini API key is missing."
        }), 500

    person_path = None
    clothing_path = None

    try:
        # Save and validate both images.
        person_path = save_uploaded_image(person)
        clothing_path = save_uploaded_image(clothing)

        # Analyze both images using Gemini.
        analysis = analyze_images(
            person_path,
            clothing_path,
            category
        )

        print("IMAGE ANALYSIS:", analysis)

        # Connect to your customized IDM-VTON Space.
        client = Client(
            HF_SPACE_ID,
            token=HF_TOKEN
        )

        person_image_data = {
            "background": handle_file(person_path),
            "layers": [],
            "composite": None
        }

        # IMPORTANT:
        # This assumes your custom Space accepts category
        # as its FOURTH /tryon input.
        result = client.predict(
            person_image_data,
            handle_file(clothing_path),
            analysis["garment_description"],
            category,
            True,
            False,
            30,
            42,
            api_name="/tryon"
        )

        if not result:
            raise RuntimeError("IDM-VTON returned no result.")

        generated_image = result[0]

        if isinstance(generated_image, dict):
            generated_image = (
                generated_image.get("path")
                or generated_image.get("url")
            )

        if not generated_image:
            raise RuntimeError("Generated image is missing.")

        # Save local generated image or use returned URL.
        if (
            isinstance(generated_image, str)
            and generated_image.startswith("http")
        ):
            result_url = generated_image

        else:
            filename = f"{uuid.uuid4().hex}.png"
            destination = os.path.join(
                GENERATED_FOLDER,
                filename
            )

            shutil.copyfile(generated_image, destination)

            result_url = f"/static/generated/{filename}"

        return jsonify({
            "success": True,
            "result_url": result_url,
            "category": category,
            "person_outfit_type": analysis["person_outfit_type"],
            "garment_description": analysis["garment_description"]
        })

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception as error:
        print("VIRTUAL TRY-ON ERROR:", repr(error))

        error_text = str(error).lower()

        if "queue is full" in error_text or "429" in error_text:
            return jsonify({
                "success": False,
                "error": "The AI server is busy. Please try again later."
            }), 503

        return jsonify({
            "success": False,
            "error": "Virtual try-on failed. Please try again."
        }), 500

    finally:
        # Remove temporary uploaded files.
        for path in (person_path, clothing_path):
            if path and os.path.exists(path):
                os.remove(path)


# ---------------------------------------
# ERROR HANDLER
# ---------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "success": False,
        "error": "Total upload size cannot exceed 12 MB."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)






