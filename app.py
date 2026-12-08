import os
import io
import json
import uuid
import base64
import time
import logging

from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError

from flask import Flask, request, jsonify, render_template, url_for
from dotenv import load_dotenv

from google import genai
from google.genai import types

from gradio_client import Client, handle_file


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

GENERATED_DIR = BASE_DIR / "static" / "generated"
GENERATED_DIR.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

IDM_SPACE_ID = os.getenv(
    "IDM_SPACE_ID",
    "yisol/IDM-VTON"
)

LEFFA_SPACE_ID = "monk7/vtryon-a"

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# Gemini client

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)


# =========================================================
# 2. CUSTOM ERRORS
# =========================================================

class ModelError(Exception):
    pass


class ValidationError(Exception):
    pass


# =========================================================
# 3. CATEGORY MAPPING
# =========================================================

CATEGORY_MAP = {
    "top": "top",
    "bottom": "bottom",
    "one-piece": "one_piece",
    "one_piece": "one_piece"
}

LEFFA_CATEGORY_MAP = {
    "top": "upper",
    "bottom": "lower",
    "one_piece": "dress"
}


# =========================================================
# 4. IMAGE READING AND VALIDATION
# =========================================================

def read_image(uploaded_file):

    if not uploaded_file:
        raise ValidationError(
            "Please upload both images."
        )

    try:

        uploaded_file.stream.seek(0)

        image = Image.open(uploaded_file.stream)
        image.verify()

        uploaded_file.stream.seek(0)

        image = Image.open(
            uploaded_file.stream
        ).convert("RGB")

        if image.width < 64 or image.height < 64:
            raise ValidationError(
                "Image resolution is too small. "
                "Please upload a clearer image."
            )

        if image.width * image.height > 20_000_000:
            raise ValidationError(
                "Image is too large. Please upload a smaller image."
            )

        buffer = io.BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=92
        )

        return image, buffer.getvalue()

    except ValidationError:
        raise

    except (UnidentifiedImageError, OSError):
        raise ValidationError(
            "Invalid image. Please upload a JPG, PNG or WEBP image."
        )


# =========================================================
# 5. GEMINI IMAGE ANALYSIS
# =========================================================

def analyze_images(person_bytes, clothing_bytes):

    if not gemini_client:
        raise ModelError(
            "Gemini API key is missing. "
            "Check GEMINI_API_KEY in your environment."
        )

    prompt = """
You are an image classification system for a virtual try-on app.

You will receive TWO images.

IMAGE 1: PERSON PHOTO
IMAGE 2: PRODUCT CLOTHING PHOTO

PART A: PERSON PHOTO

Identify the clothing structure currently worn by the person.

Choose exactly one:

one_piece:
A connected dress, gown, jumpsuit, or another single garment
covering both upper and lower body.

separates:
Separate upper and lower clothing, such as a T-shirt with jeans,
shirt with trousers, or top with skirt.

unclear:
The outfit cannot be identified reliably.

PART B: PRODUCT PHOTO

Identify the primary garment shown in the product image.

Choose exactly one:

top:
Shirt, T-shirt, blouse, jacket, sweater, etc.

bottom:
Trousers, jeans, shorts, skirt, etc.

one_piece:
Dress, gown, jumpsuit, etc.

unclear:
The garment cannot be identified reliably.

Ignore accessories and background objects.

If the clothing structure is ambiguous, partially hidden,
or multiple garments are present, use unclear.

Return ONLY valid JSON in this exact structure:

{
  "person_outfit": "separates",
  "garment_type": "top",
  "person_confidence": 0.95,
  "garment_confidence": 0.95,
  "reason": "Brief explanation"
}

Confidence must be a number between 0 and 1.
Do not invent information.
"""

    for attempt in range(4):

        try:

            response = gemini_client.models.generate_content(

                model=GEMINI_MODEL,

                contents=[
                    prompt,

                    "IMAGE 1: PERSON PHOTO",

                    types.Part.from_bytes(
                        data=person_bytes,
                        mime_type="image/jpeg"
                    ),

                    "IMAGE 2: PRODUCT PHOTO",

                    types.Part.from_bytes(
                        data=clothing_bytes,
                        mime_type="image/jpeg"
                    )
                ],

                config=types.GenerateContentConfig(
                    temperature=0,
                    response_mime_type="application/json",
                    http_options=types.HttpOptions(
                        timeout=120000
                    )
                )
            )

            if not response.text:
                raise ModelError(
                    "Gemini returned an empty analysis response."
                )

            result = json.loads(response.text)

            required_fields = [
                "person_outfit",
                "garment_type",
                "person_confidence",
                "garment_confidence"
            ]

            for field in required_fields:
                if field not in result:
                    raise ModelError(
                        "Gemini returned incomplete image analysis."
                    )

            valid_person_types = {
                "one_piece",
                "separates",
                "unclear"
            }

            valid_garment_types = {
                "top",
                "bottom",
                "one_piece",
                "unclear"
            }

            if result["person_outfit"] not in valid_person_types:
                raise ModelError(
                    "Invalid person outfit classification."
                )

            if result["garment_type"] not in valid_garment_types:
                raise ModelError(
                    "Invalid product classification."
                )

            result["person_confidence"] = float(
                result["person_confidence"]
            )

            result["garment_confidence"] = float(
                result["garment_confidence"]
            )

            return result

        except ModelError:
            raise

        except Exception as error:

            error_message = str(error)

            logger.exception(
                "GEMINI ANALYSIS ERROR"
            )

            # Retry temporary server and quota errors.

            temporary_error = any(
                code in error_message
                for code in [
                    "503",
                    "UNAVAILABLE",
                    "429",
                    "RESOURCE_EXHAUSTED",
                    "500",
                    "502",
                    "504"
                ]
            )

            if temporary_error and attempt < 3:

                wait_time = 2 ** (attempt + 1)

                logger.warning(
                    "Gemini temporary error. "
                    "Retrying in %s seconds.",
                    wait_time
                )

                time.sleep(wait_time)

                continue

            raise ModelError(
                f"Gemini analysis failed: {error_message[:300]}"
            )


# =========================================================
# 6. COMPATIBILITY VALIDATION
# =========================================================

def check_compatibility(analysis, selected_category):

    person_outfit = analysis["person_outfit"]

    garment_type = analysis["garment_type"]

    person_confidence = analysis["person_confidence"]

    garment_confidence = analysis["garment_confidence"]

    selected_category = CATEGORY_MAP.get(
        selected_category.lower()
    )

    if not selected_category:
        raise ValidationError(
            "Please select a valid clothing category."
        )

    confidence_threshold = 0.80

    if person_outfit == "unclear":
        raise ValidationError(
            "We could not identify the person's current outfit. "
            "Please upload a clearer full-body photo."
        )

    if garment_type == "unclear":
        raise ValidationError(
            "We could not identify the product garment. "
            "Please upload a clearer product image."
        )

    if person_confidence < confidence_threshold:
        raise ValidationError(
            "The person's outfit could not be identified confidently. "
            "Please upload another photo."
        )

    if garment_confidence < confidence_threshold:
        raise ValidationError(
            "The product category could not be identified confidently. "
            "Please upload another product photo."
        )

    # Check selected category against product category.

    if garment_type != selected_category:

        raise ValidationError(
            f"You selected "
            f"{selected_category.replace('_', ' ').title()}, "
            f"but the uploaded product appears to be "
            f"{garment_type.replace('_', ' ').title()}. "
            "Please select the correct category."
        )

    # A one-piece outfit cannot be used for separate top/bottom try-on.

    if (
        person_outfit == "one_piece"
        and selected_category in ["top", "bottom"]
    ):

        raise ValidationError(
            "The person appears to be wearing a one-piece outfit. "
            "Please upload a person photo wearing separate top and "
            "bottom clothing, or select One-piece."
        )

    return True


# =========================================================
# 7. IDM-VTON GENERATION
# =========================================================

def generate_with_idm(person_path, clothing_path, category):

    try:

        logger.info(
            "Starting IDM-VTON generation."
        )

        client = Client(
            IDM_SPACE_ID,
            hf_token=HF_TOKEN if HF_TOKEN else None,
            verbose=False
        )

        garment_description = {
            "top": "A garment",
            "one_piece": "A dress"
        }.get(category, "A garment")

        result = client.predict(

            handle_file(str(person_path)),

            handle_file(str(clothing_path)),

            garment_description,

            True,

            False,

            30,

            42,

            api_name="/tryon"
        )

        if not result:
            raise ModelError(
                "IDM-VTON did not return an image."
            )

        generated_image = result[0]

        if isinstance(generated_image, dict):

            generated_image = (
                generated_image.get("path")
                or generated_image.get("url")
            )

        if not generated_image:
            raise ModelError(
                "IDM-VTON returned an invalid image."
            )

        output_image = Image.open(
            generated_image
        ).convert("RGB")

        logger.info(
            "IDM-VTON generation successful."
        )

        return output_image

    except ModelError:
        raise

    except Exception as error:

        logger.exception(
            "IDM-VTON ERROR"
        )

        raise ModelError(
            f"IDM-VTON generation failed: {str(error)[:300]}"
        )


# =========================================================
# 8. LEFFA GENERATION
# =========================================================

def generate_with_leffa(person_path, clothing_path, category):

    try:

        logger.info(
            "Starting Leffa generation."
        )

        leffa_category = LEFFA_CATEGORY_MAP[category]

        # Connect to the official public Leffa Space.

        client = Client(
            LEFFA_SPACE_ID,
            hf_token=HF_TOKEN if HF_TOKEN else None,
            verbose=False
        )

        # Use the Gradio API rather than a guessed REST endpoint.

        result = client.predict(

            person_image=handle_file(
                str(person_path)
            ),

            garment_image=handle_file(
                str(clothing_path)
            ),

            category=leffa_category,

            garment_is_worn=False,

            request_hash=str(uuid.uuid4()),

            steps=30,

            scale=2.5,

            seed=42,

            api_name="/tryon"
        )

        if not isinstance(result, dict):

            raise ModelError(
                "Leffa returned an unexpected response."
            )

        if not result.get("ok"):

            raise ModelError(
                f"Leffa error ({result.get('error_code')}): "
                f"{result.get('message', 'Generation failed')}. "
                f"Stage: {result.get('stage', 'unknown')}"
            )

        image_data = result.get("image")

        if not image_data:

            raise ModelError(
                "Leffa returned no generated image."
            )

        # Remove the data URI prefix if present.

        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data)

        output_image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        logger.info(
            "Leffa generation successful."
        )

        return output_image

    except ModelError:
        raise

    except Exception as error:

        logger.exception(
            "LEFFA ERROR"
        )

        raise ModelError(
            f"Leffa generation failed: {str(error)[:300]}"
        )


# =========================================================
# 9. SAVE GENERATED IMAGE
# =========================================================

def save_generated_image(image):

    filename = f"{uuid.uuid4().hex}.jpg"

    output_path = GENERATED_DIR / filename

    image.save(
        output_path,
        format="JPEG",
        quality=94
    )

    return filename


# =========================================================
# 10. HOME PAGE
# =========================================================

@app.route("/")
def home():

    return render_template(
        "virtual_try_on.html"
    )


# =========================================================
# 11. MAIN VIRTUAL TRY-ON API
# =========================================================

@app.route("/api/try-on", methods=["POST"])
def try_on():

    person_path = None
    clothing_path = None

    try:

        # ---------------------------------------------
        # Receive frontend data
        # ---------------------------------------------

        person_file = request.files.get(
            "person_photo"
        )

        clothing_file = request.files.get(
            "clothing_photo"
        )

        category = request.form.get(
            "category",
            ""
        ).strip()

        gender = request.form.get(
            "gender",
            ""
        ).strip()

        if not person_file or not clothing_file:

            raise ValidationError(
                "Please upload both person and clothing images."
            )

        if not category:

            raise ValidationError(
                "Please select a clothing category."
            )

        if category.lower() not in CATEGORY_MAP:

            raise ValidationError(
                "Invalid clothing category selected."
            )

        # Gender is accepted from the frontend.
        # It is not currently used for model routing.

        # ---------------------------------------------
        # Validate images
        # ---------------------------------------------

        person_image, person_bytes = read_image(
            person_file
        )

        clothing_image, clothing_bytes = read_image(
            clothing_file
        )

        # ---------------------------------------------
        # Save temporary images
        # ---------------------------------------------

        request_id = uuid.uuid4().hex

        person_path = BASE_DIR / (
            f"person_{request_id}.jpg"
        )

        clothing_path = BASE_DIR / (
            f"clothing_{request_id}.jpg"
        )

        person_image.save(
            person_path,
            format="JPEG"
        )

        clothing_image.save(
            clothing_path,
            format="JPEG"
        )

        # ---------------------------------------------
        # Gemini image analysis
        # ---------------------------------------------

        logger.info(
            "Starting Gemini image analysis."
        )

        analysis = analyze_images(
            person_bytes,
            clothing_bytes
        )

        logger.info(
            "Image analysis result: %s",
            analysis
        )

        # ---------------------------------------------
        # Compatibility validation
        # ---------------------------------------------

        check_compatibility(
            analysis,
            category
        )

        normalized_category = CATEGORY_MAP[
            category.lower()
        ]

        # ---------------------------------------------
        # Select model
        # ---------------------------------------------

        if normalized_category == "bottom":

            logger.info(
                "Routing request to Leffa."
            )

            generated_image = generate_with_leffa(
                person_path,
                clothing_path,
                normalized_category
            )

        else:

            logger.info(
                "Routing request to IDM-VTON."
            )

            generated_image = generate_with_idm(
                person_path,
                clothing_path,
                normalized_category
            )

        # ---------------------------------------------
        # Save result
        # ---------------------------------------------

        filename = save_generated_image(
            generated_image
        )

        result_url = url_for(
            "static",
            filename=f"generated/{filename}"
        )

        logger.info(
            "Try-on completed successfully."
        )

        return jsonify({
            "success": True,
            "result_url": result_url,
            "error": None
        })

    except ValidationError as error:

        logger.warning(
            "VALIDATION ERROR: %s",
            error
        )

        return jsonify({
            "success": False,
            "result_url": None,
            "error": str(error)
        }), 400

    except ModelError as error:

        logger.error(
            "MODEL ERROR: %s",
            error
        )

        return jsonify({
            "success": False,
            "result_url": None,
            "error": str(error)
        }), 500

    except Exception as error:

        logger.exception(
            "UNEXPECTED API ERROR"
        )

        return jsonify({
            "success": False,
            "result_url": None,
            "error": f"Unexpected error: {str(error)[:300]}"
        }), 500

    finally:

        # ---------------------------------------------
        # Remove temporary uploaded files
        # ---------------------------------------------

        if person_path and person_path.exists():
            person_path.unlink()

        if clothing_path and clothing_path.exists():
            clothing_path.unlink()


# =========================================================
# 12. HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify({

        "status": "running",

        "gemini_configured": bool(
            GEMINI_API_KEY
        ),

        "gemini_model": GEMINI_MODEL,

        "idm_space": IDM_SPACE_ID,

        "leffa_space": LEFFA_SPACE_ID

    })


# =========================================================
# 13. RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=int(
            os.getenv("PORT", 5000)
        ),

        debug=False

    )







