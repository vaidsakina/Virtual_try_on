import os
import io
import json
import uuid
import base64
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

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

IDM_SPACE_ID = os.getenv(
    "IDM_SPACE_ID",
    "yisol/IDM-VTON"
)

LEFFA_SPACE_URL = os.getenv(
    "LEFFA_SPACE_URL",
    "https://monk7-vtryon-a.hf.space"
).rstrip("/")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

if not GEMINI_API_KEY:
    logger.warning("GEMINI_API_KEY is missing.")

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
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
# 4. IMAGE UTILITIES
# =========================================================

def read_image(uploaded_file):
    """
    Reads an uploaded image and validates it.
    Returns RGB image and JPEG bytes.
    """

    if not uploaded_file:
        raise ValidationError("Please upload both images.")

    try:
        uploaded_file.stream.seek(0)

        image = Image.open(uploaded_file.stream)
        image.verify()

        uploaded_file.stream.seek(0)

        image = Image.open(uploaded_file.stream).convert("RGB")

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
        image.save(buffer, format="JPEG", quality=92)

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
    """
    Analyses the person's existing outfit and the product garment.

    Returns:
    {
        "person_outfit": "one_piece/separates/unclear",
        "garment_type": "top/bottom/one_piece/unclear",
        "person_confidence": 0.95,
        "garment_confidence": 0.95,
        "reason": "..."
    }
    """

    if not gemini_client:
        raise ModelError(
            "Gemini API key is missing. Check your GEMINI_API_KEY."
        )

    prompt = """
You are an image classification system for a virtual try-on application.

You will receive TWO images.

IMAGE 1: PERSON PHOTO
IMAGE 2: PRODUCT CLOTHING PHOTO

Analyze both images independently.

PART A: PERSON PHOTO

Determine the clothing structure currently worn by the person.

Choose exactly one:

- one_piece: The person is wearing a connected dress, gown,
  jumpsuit, or another single connected garment covering
  both upper and lower body.

- separates: The person is wearing separate upper and lower
  clothing, such as a shirt with trousers, T-shirt with jeans,
  or top with skirt.

- unclear: The person's outfit cannot be identified reliably.

Do not classify based on color or style.
Look at the actual clothing structure.

PART B: PRODUCT PHOTO

Identify the primary garment shown in the product image.

Choose exactly one:

- top: Shirt, T-shirt, blouse, jacket, sweater, etc.
- bottom: Trousers, jeans, shorts, skirt, etc.
- one_piece: Dress, gown, jumpsuit, etc.
- unclear: The garment cannot be identified reliably.

Ignore accessories and background objects.

IMPORTANT:
If the garment is partially visible, ambiguous, or multiple
garments are present, use unclear.

Return ONLY valid JSON in this exact structure:

{
  "person_outfit": "one_piece",
  "garment_type": "top",
  "person_confidence": 0.95,
  "garment_confidence": 0.95,
  "reason": "Brief explanation"
}

Confidence must be a number between 0 and 1.
Do not invent information.
"""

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
                response_mime_type="application/json"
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
            "one_piece", "separates", "unclear"
        }

        valid_garment_types = {
            "top", "bottom", "one_piece", "unclear"
        }

        if result["person_outfit"] not in valid_person_types:
            raise ModelError("Invalid person outfit classification.")

        if result["garment_type"] not in valid_garment_types:
            raise ModelError("Invalid product classification.")

        return result

    except ModelError:
        raise

    except Exception as error:
        logger.exception("GEMINI ANALYSIS ERROR")

        raise ModelError(
            f"Gemini analysis failed: {str(error)[:300]}"
        )


# =========================================================
# 6. COMPATIBILITY VALIDATION
# =========================================================

def check_compatibility(analysis, selected_category):

    person_outfit = analysis["person_outfit"]
    garment_type = analysis["garment_type"]

    person_confidence = float(
        analysis["person_confidence"]
    )

    garment_confidence = float(
        analysis["garment_confidence"]
    )

    selected_category = CATEGORY_MAP.get(
        selected_category.lower()
    )

    if not selected_category:
        raise ValidationError(
            "Please select a valid clothing category."
        )

    # Reject uncertain classifications.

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

    # Product must match selected category.

    if garment_type != selected_category:
        raise ValidationError(
            f"You selected {selected_category.replace('_', ' ').title()}, "
            f"but the uploaded product appears to be "
            f"{garment_type.replace('_', ' ').title()}. "
            "Please select the correct category or upload another product."
        )

    # A one-piece outfit cannot be used for separate top/bottom replacement.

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
        logger.info("Starting IDM-VTON generation.")

        client = Client(
            IDM_SPACE_ID,
            hf_token=HF_TOKEN if HF_TOKEN else None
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

        # The public Space returns generated image first
        # and mask image second.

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

        return output_image

    except ModelError:
        raise

    except Exception as error:
        logger.exception("IDM-VTON ERROR")

        raise ModelError(
            f"IDM-VTON generation failed: {str(error)[:300]}"
        )


# =========================================================
# 8. LEFFA GENERATION
# =========================================================

def generate_with_leffa(person_path, clothing_path, category):

    try:
        logger.info("Starting Leffa generation.")

        leffa_category = LEFFA_CATEGORY_MAP[category]

        with open(person_path, "rb") as person_file, \
             open(clothing_path, "rb") as clothing_file:

            files = {
                "person_image": (
                    "person.jpg",
                    person_file,
                    "image/jpeg"
                ),
                "garment_image": (
                    "garment.jpg",
                    clothing_file,
                    "image/jpeg"
                )
            }

            data = {
                "category": leffa_category,
                "garment_is_worn": "false",
                "request_hash": str(uuid.uuid4()),
                "steps": "30",
                "scale": "2.5",
                "seed": "42"
            }

            response = requests.post(
                f"{LEFFA_SPACE_URL}/tryon",
                files=files,
                data=data,
                timeout=240
            )

        response.raise_for_status()

        result = response.json()

        if not result.get("ok"):
            error_code = result.get(
                "error_code",
                "UNKNOWN"
            )

            error_message = result.get(
                "message",
                "Leffa could not generate the image."
            )

            raise ModelError(
                f"Leffa error ({error_code}): {error_message}"
            )

        image_data = result.get("image")

        if not image_data:
            raise ModelError(
                "Leffa returned no generated image."
            )

        # Remove data URI prefix.

        if "," in image_data:
            image_data = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(image_data)

        output_image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        return output_image

    except ModelError:
        raise

    except requests.exceptions.Timeout:
        raise ModelError(
            "Leffa took too long to respond. Please try again."
        )

    except Exception as error:
        logger.exception("LEFFA ERROR")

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
# 10. MAIN PAGE
# =========================================================

@app.route("/")
def home():

    return render_template("virtual_try_on.html")


# =========================================================
# 11. VIRTUAL TRY-ON API
# =========================================================

@app.route("/api/try-on", methods=["POST"])
def try_on():

    try:

        # ---------------------------------------------
        # Read frontend inputs
        # ---------------------------------------------

        person_file = request.files.get("person_photo")
        clothing_file = request.files.get("clothing_photo")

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

        # Gender is accepted from the existing frontend.
        # It is not currently used for model routing.

        # ---------------------------------------------
        # Validate and prepare images
        # ---------------------------------------------

        person_image, person_bytes = read_image(person_file)

        clothing_image, clothing_bytes = read_image(clothing_file)

        # ---------------------------------------------
        # Save temporary images
        # ---------------------------------------------

        request_id = uuid.uuid4().hex

        person_path = BASE_DIR / f"person_{request_id}.jpg"
        clothing_path = BASE_DIR / f"clothing_{request_id}.jpg"

        person_image.save(person_path, format="JPEG")
        clothing_image.save(clothing_path, format="JPEG")

        try:

            # -----------------------------------------
            # Gemini image analysis
            # -----------------------------------------

            logger.info("Starting Gemini image analysis.")

            analysis = analyze_images(
                person_bytes,
                clothing_bytes
            )

            logger.info(
                "Image analysis result: %s",
                analysis
            )

            # -----------------------------------------
            # Compatibility validation
            # -----------------------------------------

            check_compatibility(
                analysis,
                category
            )

            normalized_category = CATEGORY_MAP[
                category.lower()
            ]

            # -----------------------------------------
            # Route to selected model
            # -----------------------------------------

            if normalized_category == "bottom":

                generated_image = generate_with_leffa(
                    person_path,
                    clothing_path,
                    normalized_category
                )

            else:

                generated_image = generate_with_idm(
                    person_path,
                    clothing_path,
                    normalized_category
                )

            # -----------------------------------------
            # Save result
            # -----------------------------------------

            filename = save_generated_image(
                generated_image
            )

            result_url = url_for(
                "static",
                filename=f"generated/{filename}"
            )

            logger.info(
                "Try-on completed successfully: %s",
                filename
            )

            return jsonify({
                "success": True,
                "result_url": result_url,
                "error": None
            })

        finally:

            # Remove temporary uploaded images.

            if person_path.exists():
                person_path.unlink()

            if clothing_path.exists():
                clothing_path.unlink()

    except ValidationError as error:

        return jsonify({
            "success": False,
            "result_url": None,
            "error": str(error)
        }), 400

    except ModelError as error:

        logger.error("MODEL ERROR: %s", error)

        return jsonify({
            "success": False,
            "result_url": None,
            "error": str(error)
        }), 500

    except Exception as error:

        logger.exception("UNEXPECTED API ERROR")

        return jsonify({
            "success": False,
            "result_url": None,
            "error": f"Unexpected error: {str(error)[:300]}"
        }), 500


# =========================================================
# 12. HEALTH CHECK
# =========================================================

@app.route("/health")
def health():

    return jsonify({
        "status": "running",
        "gemini_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "idm_space": IDM_SPACE_ID,
        "leffa_space": LEFFA_SPACE_URL
    })


# =========================================================
# 13. RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )







