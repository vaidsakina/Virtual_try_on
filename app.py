import os
import io
import json
import uuid
import base64
import time
import logging
import tempfile
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError
from flask import Flask, request, jsonify, render_template, url_for
from dotenv import load_dotenv

from google import genai
from google.genai import types

from gradio_client import Client, handle_file


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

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


# --------------------------------------------------
# GEMINI CLIENT
# --------------------------------------------------

gemini_client = None

if GEMINI_API_KEY:
    gemini_client = genai.Client(
        api_key=GEMINI_API_KEY
    )


# --------------------------------------------------
# CATEGORY MAPPING
# --------------------------------------------------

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


# --------------------------------------------------
# CUSTOM ERRORS
# --------------------------------------------------

class ModelError(Exception):
    pass


# --------------------------------------------------
# IMAGE VALIDATION
# --------------------------------------------------

def read_image(file_storage):

    if not file_storage:
        raise ValueError("Please upload both images.")

    try:
        image_bytes = file_storage.read()

        if not image_bytes:
            raise ValueError("An uploaded image is empty.")

        image = Image.open(io.BytesIO(image_bytes))

        image.verify()

        image = Image.open(io.BytesIO(image_bytes))
        image = image.convert("RGB")

        width, height = image.size

        if width < 64 or height < 64:
            raise ValueError(
                "Image dimensions are too small."
            )

        if width * height > 20_000_000:
            raise ValueError(
                "Image resolution is too large. "
                "Please upload a smaller image."
            )

        output = io.BytesIO()

        image.save(
            output,
            format="JPEG",
            quality=90
        )

        output.seek(0)

        return image, output.getvalue()

    except (UnidentifiedImageError, OSError):
        raise ValueError(
            "Invalid image. Please upload a valid JPG or PNG image."
        )


# --------------------------------------------------
# GEMINI IMAGE ANALYSIS
# --------------------------------------------------

def analyze_images(person_bytes, clothing_bytes):

    if not gemini_client:
        raise ModelError(
            "Gemini API key is missing. "
            "Please configure GEMINI_API_KEY."
        )

    prompt = """
You are an image classification system for a virtual try-on application.

Analyze the two provided images.

IMAGE 1:
A person who wants to try on a garment.

IMAGE 2:
The garment/product image.

Identify:

1. person_outfit:
   - "one_piece" if the person is wearing a dress,
     jumpsuit, or another single-piece outfit.
   - "separates" if the person is wearing separate
     upper and lower garments.
   - "unclear" if the outfit cannot be determined.

2. product_category:
   - "top" for shirts, T-shirts, jackets, blouses, etc.
   - "bottom" for trousers, jeans, skirts, shorts, etc.
   - "one_piece" for dresses and jumpsuits.
   - "unclear" if the product cannot be identified.

3. person_confidence:
   Confidence from 0.0 to 1.0.

4. product_confidence:
   Confidence from 0.0 to 1.0.

Return ONLY valid JSON in this exact structure:

{
    "person_outfit": "separates",
    "product_category": "top",
    "person_confidence": 0.95,
    "product_confidence": 0.95
}

Do not guess if the images are unclear.
"""

    for attempt in range(4):

        try:

            response = gemini_client.models.generate_content(
                model=GEMINI_MODEL,

                contents=[
                    prompt,

                    types.Part.from_bytes(
                        data=person_bytes,
                        mime_type="image/jpeg"
                    ),

                    types.Part.from_bytes(
                        data=clothing_bytes,
                        mime_type="image/jpeg"
                    )
                ],

                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1
                )
            )

            response_text = response.text

            if not response_text:
                raise ModelError(
                    "Gemini returned an empty response."
                )

            result = json.loads(response_text)

            required_fields = [
                "person_outfit",
                "product_category",
                "person_confidence",
                "product_confidence"
            ]

            for field in required_fields:
                if field not in result:
                    raise ModelError(
                        f"Gemini response is missing: {field}"
                    )

            if result["person_outfit"] not in [
                "one_piece",
                "separates",
                "unclear"
            ]:
                raise ModelError(
                    "Gemini returned an invalid person outfit category."
                )

            if result["product_category"] not in [
                "top",
                "bottom",
                "one_piece",
                "unclear"
            ]:
                raise ModelError(
                    "Gemini returned an invalid product category."
                )

            result["person_confidence"] = float(
                result["person_confidence"]
            )

            result["product_confidence"] = float(
                result["product_confidence"]
            )

            logger.info(
                "Gemini analysis result: %s",
                result
            )

            return result

        except ModelError:
            raise

        except Exception as error:

            error_message = str(error).upper()

            temporary_errors = [
                "503",
                "UNAVAILABLE",
                "429",
                "RESOURCE_EXHAUSTED",
                "500",
                "502",
                "504"
            ]

            is_temporary = any(
                code in error_message
                for code in temporary_errors
            )

            if is_temporary and attempt < 3:

                wait_time = 2 ** (attempt + 1)

                logger.warning(
                    "Gemini temporarily unavailable. "
                    "Retrying in %s seconds.",
                    wait_time
                )

                time.sleep(wait_time)

                continue

            logger.exception("Gemini image analysis failed.")

            raise ModelError(
                "Image analysis failed: "
                f"{type(error).__name__}: {str(error)[:300]}"
            )

    raise ModelError(
        "Gemini could not analyze the images. Please try again."
    )


# --------------------------------------------------
# COMPATIBILITY CHECK
# --------------------------------------------------

def check_compatibility(analysis, selected_category):

    person_outfit = analysis["person_outfit"]
    product_category = analysis["product_category"]

    person_confidence = analysis["person_confidence"]
    product_confidence = analysis["product_confidence"]

    if person_outfit == "unclear":
        return False, (
            "We could not clearly identify the outfit "
            "in your photo. Please upload another image."
        )

    if product_category == "unclear":
        return False, (
            "We could not identify the garment in the "
            "product image. Please upload another image."
        )

    if person_confidence < 0.80:
        return False, (
            "The person's outfit could not be identified "
            "with sufficient confidence. Please try another photo."
        )

    if product_confidence < 0.80:
        return False, (
            "The product category could not be identified "
            "with sufficient confidence. Please upload a clearer image."
        )

    if product_category != selected_category:
        return False, (
            f"The uploaded product appears to be a "
            f"{product_category.replace('_', ' ')}, but you selected "
            f"{selected_category.replace('_', ' ')}."
        )

    if (
        person_outfit == "one_piece"
        and selected_category in ["top", "bottom"]
    ):
        return False, (
            "You are wearing a one-piece outfit. "
            "Please select One-piece instead of Top or Bottom."
        )

    return True, "Images are compatible."


# --------------------------------------------------
# HELPER: OPEN MODEL OUTPUT
# --------------------------------------------------

def open_model_image(image_result):

    if isinstance(image_result, dict):

        image_result = (
            image_result.get("path")
            or image_result.get("url")
        )

    if not image_result:
        raise ModelError(
            "The model did not return a generated image."
        )

    if isinstance(image_result, Image.Image):
        return image_result.convert("RGB")

    if isinstance(image_result, str):

        if image_result.startswith("data:image"):

            try:
                encoded_data = image_result.split(",", 1)[1]

                image_bytes = base64.b64decode(
                    encoded_data
                )

                return Image.open(
                    io.BytesIO(image_bytes)
                ).convert("RGB")

            except Exception as error:
                raise ModelError(
                    f"Could not decode generated image: {error}"
                )

        if image_result.startswith("http://") or image_result.startswith("https://"):

            response = requests.get(
                image_result,
                timeout=90
            )

            response.raise_for_status()

            return Image.open(
                io.BytesIO(response.content)
            ).convert("RGB")

        return Image.open(
            image_result
        ).convert("RGB")

    raise ModelError(
        "The model returned an unsupported image format."
    )


# --------------------------------------------------
# IDM-VTON: TOP AND ONE-PIECE
# --------------------------------------------------

def generate_with_idm(
    person_path,
    clothing_path,
    category
):

    try:

        logger.info(
            "Starting IDM-VTON for category: %s",
            category
        )

        client = Client(
            IDM_SPACE_ID,
            token=HF_TOKEN if HF_TOKEN else None,
            verbose=False
        )

        garment_description = {
            "top": "A garment",
            "one_piece": "A dress"
        }.get(category, "A garment")

        person_input = {
            "background": handle_file(
                str(person_path)
            ),
            "layers": [],
            "composite": None
        }

        result = client.predict(

            dict=person_input,

            garm_img=handle_file(
                str(clothing_path)
            ),

            garment_des=garment_description,

            is_checked=True,

            is_checked_crop=False,

            denoise_steps=30,

            seed=42,

            api_name="/tryon"
        )

        logger.info(
            "IDM-VTON response type: %s",
            type(result)
        )

        if not result:
            raise ModelError(
                "IDM-VTON returned an empty response."
            )

        if isinstance(result, (list, tuple)):

            if len(result) == 0:
                raise ModelError(
                    "IDM-VTON did not generate an image."
                )

            generated_image = result[0]

        else:
            generated_image = result

        output_image = open_model_image(
            generated_image
        )

        logger.info(
            "IDM-VTON generation completed."
        )

        return output_image

    except ModelError:
        raise

    except Exception as error:

        logger.exception(
            "FULL IDM-VTON ERROR"
        )

        raise ModelError(
            "IDM-VTON generation failed: "
            f"{type(error).__name__}: {str(error)[:500]}"
        )


# --------------------------------------------------
# LEFFA: BOTTOMS
# --------------------------------------------------

def generate_with_leffa(
    person_path,
    clothing_path,
    category
):

    try:

        logger.info(
            "Starting Leffa for category: %s",
            category
        )

        client = Client(
            LEFFA_SPACE_ID,
            token=HF_TOKEN if HF_TOKEN else None,
            verbose=False
        )

        leffa_category = LEFFA_CATEGORY_MAP.get(
            category
        )

        if not leffa_category:
            raise ModelError(
                "Unsupported category for Leffa."
            )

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

        logger.info(
            "Leffa response type: %s",
            type(result)
        )

        if not result:
            raise ModelError(
                "Leffa returned an empty response."
            )

        if isinstance(result, dict):

            if result.get("ok") is False:

                raise ModelError(
                    result.get(
                        "error",
                        "Leffa could not generate the image."
                    )
                )

            generated_image = (
                result.get("image")
                or result.get("output")
                or result.get("path")
            )

        elif isinstance(result, (list, tuple)):

            generated_image = (
                result[0] if result else None
            )

        else:

            generated_image = result

        if isinstance(generated_image, dict):

            generated_image = (
                generated_image.get("path")
                or generated_image.get("url")
                or generated_image.get("image")
            )

        output_image = open_model_image(
            generated_image
        )

        logger.info(
            "Leffa generation completed."
        )

        return output_image

    except ModelError:
        raise

    except Exception as error:

        logger.exception(
            "FULL LEFFA ERROR"
        )

        raise ModelError(
            "Leffa generation failed: "
            f"{type(error).__name__}: {str(error)[:500]}"
        )


# --------------------------------------------------
# SAVE GENERATED IMAGE
# --------------------------------------------------

def save_generated_image(image):

    filename = f"{uuid.uuid4().hex}.jpg"

    output_path = GENERATED_DIR / filename

    image.save(
        output_path,
        format="JPEG",
        quality=95
    )

    return filename


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():

    return render_template(
        "virtual_try_on.html"
    )


# --------------------------------------------------
# VIRTUAL TRY-ON API
# --------------------------------------------------

@app.route(
    "/api/try-on",
    methods=["POST"]
)
def virtual_try_on():

    temp_paths = []

    try:

        # ------------------------------------------
        # GET FORM DATA
        # ------------------------------------------

        person_file = request.files.get(
            "person_photo"
        )

        clothing_file = request.files.get(
            "clothing_photo"
        )

        selected_category = request.form.get(
            "category",
            ""
        ).strip().lower()

        gender = request.form.get(
            "gender",
            ""
        ).strip()

        # ------------------------------------------
        # BASIC VALIDATION
        # ------------------------------------------

        if not person_file or not clothing_file:

            return jsonify({
                "success": False,
                "error": "Please upload both images."
            }), 400

        if selected_category not in CATEGORY_MAP:

            return jsonify({
                "success": False,
                "error": "Please select a valid garment category."
            }), 400

        selected_category = CATEGORY_MAP[
            selected_category
        ]

        # ------------------------------------------
        # READ AND VALIDATE IMAGES
        # ------------------------------------------

        person_image, person_bytes = read_image(
            person_file
        )

        clothing_image, clothing_bytes = read_image(
            clothing_file
        )

        # ------------------------------------------
        # SAVE TEMPORARY IMAGES
        # ------------------------------------------

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as person_temp:

            person_image.save(
                person_temp,
                format="JPEG",
                quality=95
            )

            person_path = Path(
                person_temp.name
            )

            temp_paths.append(person_path)

        with tempfile.NamedTemporaryFile(
            suffix=".jpg",
            delete=False
        ) as clothing_temp:

            clothing_image.save(
                clothing_temp,
                format="JPEG",
                quality=95
            )

            clothing_path = Path(
                clothing_temp.name
            )

            temp_paths.append(clothing_path)

        # ------------------------------------------
        # GEMINI IMAGE ANALYSIS
        # ------------------------------------------

        logger.info(
            "Starting Gemini image analysis."
        )

        analysis = analyze_images(
            person_bytes,
            clothing_bytes
        )

        # ------------------------------------------
        # CHECK COMPATIBILITY
        # ------------------------------------------

        compatible, message = check_compatibility(
            analysis,
            selected_category
        )

        if not compatible:

            return jsonify({
                "success": False,
                "error": message,
                "analysis": analysis
            }), 400

        # ------------------------------------------
        # ROUTE TO THE CORRECT MODEL
        # ------------------------------------------

        if selected_category == "bottom":

            logger.info(
                "Routing request to Leffa."
            )

            generated_image = generate_with_leffa(
                person_path,
                clothing_path,
                selected_category
            )

        else:

            logger.info(
                "Routing request to IDM-VTON."
            )

            generated_image = generate_with_idm(
                person_path,
                clothing_path,
                selected_category
            )

        # ------------------------------------------
        # SAVE RESULT
        # ------------------------------------------

        filename = save_generated_image(
            generated_image
        )

        result_url = url_for(
            "static",
            filename=f"generated/{filename}",
            _external=True
        )

        logger.info(
            "Virtual try-on completed successfully."
        )

        return jsonify({
            "success": True,
            "result_url": result_url,
            "error": None
        }), 200

    except ValueError as error:

        logger.warning(
            "Input validation error: %s",
            error
        )

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except ModelError as error:

        logger.error(
            "Model error: %s",
            error
        )

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500

    except Exception as error:

        logger.exception(
            "Unexpected virtual try-on error."
        )

        return jsonify({
            "success": False,
            "error": (
                "Something went wrong: "
                f"{type(error).__name__}: {str(error)[:300]}"
            )
        }), 500

    finally:

        # ------------------------------------------
        # CLEAN TEMPORARY FILES
        # ------------------------------------------

        for path in temp_paths:

            try:

                if path.exists():
                    path.unlink()

            except Exception:

                logger.warning(
                    "Could not remove temporary file: %s",
                    path
                )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health")
def health():

    return jsonify({
        "status": "healthy",
        "gemini_configured": bool(GEMINI_API_KEY),
        "idm_space": IDM_SPACE_ID,
        "leffa_space": LEFFA_SPACE_ID
    })


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=True
    )








