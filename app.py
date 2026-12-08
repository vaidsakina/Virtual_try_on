import os
import uuid
import json
import base64
import tempfile
import requests

from io import BytesIO

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from gradio_client import Client, handle_file
from google import genai
from google.genai import types


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

IDM_SPACE_ID = os.getenv(
    "IDM_SPACE_ID", "yisol/IDM-VTON"
)

LEFFA_SPACE_URL = os.getenv(
    "LEFFA_SPACE_URL",
    "https://monk7-vtryon-a.hf.space"
).rstrip("/")

HF_TOKEN = os.getenv("HF_TOKEN")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash-lite"
)

CONFIDENCE_THRESHOLD = 0.80

GENERATED_FOLDER = os.path.join(
    app.static_folder,
    "generated"
)

os.makedirs(GENERATED_FOLDER, exist_ok=True)

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY else None
)


# ==================================================
# 2. CATEGORY SETTINGS
# ==================================================

CATEGORIES = {
    "Top": {
        "Men": "men's top",
        "Women": "women's top"
    },
    "Bottom": {
        "Men": "men's trousers",
        "Women": "women's trousers"
    },
    "One-piece": {
        "Men": "men's one-piece outfit",
        "Women": "women's one-piece outfit"
    }
}

PRODUCT_CATEGORY_MAP = {
    "Top": "top",
    "Bottom": "bottom",
    "One-piece": "one_piece"
}


# ==================================================
# 3. CUSTOM ERRORS
# ==================================================

class ValidationError(Exception):
    pass


class ModelError(Exception):
    pass


# ==================================================
# 4. HOME PAGE
# ==================================================

@app.route("/")
def home():
    return render_template("virtual_try_on.html")


# ==================================================
# 5. SAVE AND VALIDATE UPLOADED IMAGES
# ==================================================

def save_uploaded_image(uploaded_file):

    temp_path = None

    try:

        uploaded_file.stream.seek(0)

        image = Image.open(uploaded_file.stream)

        if image.format not in ["JPEG", "PNG"]:
            raise ValueError(
                "Only JPG and PNG images are allowed."
            )

        image.verify()

        uploaded_file.stream.seek(0)

        image = Image.open(uploaded_file.stream)

        if image.width < 64 or image.height < 64:
            raise ValueError(
                "Image is too small. Upload a clearer image."
            )

        if image.width * image.height > 20_000_000:
            raise ValueError(
                "Image resolution is too large."
            )

        extension = (
            ".jpg" if image.format == "JPEG" else ".png"
        )

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        )

        temp_path = temp_file.name

        with temp_file:
            uploaded_file.stream.seek(0)

            while True:
                chunk = uploaded_file.stream.read(1024 * 1024)

                if not chunk:
                    break

                temp_file.write(chunk)

        return temp_path

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        raise ValueError(
            "Invalid image. Please upload a valid JPG or PNG."
        )

    except Exception:

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        raise


# ==================================================
# 6. PREPARE IMAGES FOR GEMINI
# ==================================================

def prepare_image_for_gemini(image_path):

    with Image.open(image_path) as image:

        image = image.convert("RGB")
        image.thumbnail((1200, 1200))

        buffer = BytesIO()

        image.save(
            buffer,
            format="JPEG",
            quality=85
        )

        return buffer.getvalue()


# ==================================================
# 7. GEMINI IMAGE ANALYSIS
# ==================================================

def analyze_images(
    person_path,
    clothing_path,
    selected_category
):

    if not gemini_client:

        raise ValidationError(
            "Gemini API key is missing. "
            "Please configure GEMINI_API_KEY."
        )

    person_bytes = prepare_image_for_gemini(
        person_path
    )

    clothing_bytes = prepare_image_for_gemini(
        clothing_path
    )

    prompt = f"""
You are a strict image compatibility checker
for an AI virtual try-on application.

You receive two images.

IMAGE 1: Person/model photograph.
IMAGE 2: Product clothing photograph.

USER SELECTED CATEGORY: {selected_category}

Analyze both images independently.

PERSON IMAGE CLASSIFICATION:

Classify the person's visible outfit as:

- one_piece:
  Dress, jumpsuit, romper, or continuous one-piece garment.

- separates:
  Clearly separate upper-body and lower-body garments.
  Examples: T-shirt with jeans, shirt with trousers,
  top with skirt.

- unclear:
  The outfit is cropped, hidden, ambiguous,
  or cannot be reliably identified.

PRODUCT IMAGE CLASSIFICATION:

Classify the actual product garment as:

- top:
  T-shirt, shirt, blouse, jacket, etc.

- bottom:
  Trousers, jeans, shorts, skirt, etc.

- one_piece:
  Dress, jumpsuit, romper, etc.

- unclear:
  Garment category cannot be identified.

IMPORTANT:

1. Analyze the actual visible clothing.
2. Never infer product category from user selection.
3. A long shirt is not automatically a dress.
4. A two-piece set is still separates.
5. A dress remains one_piece even if it has a belt.
6. Do not mistake a belt for a dress.
7. If clothing is unclear, return unclear.
8. Do not guess hidden clothing.
9. Be conservative.

Return only valid JSON in this structure:

{{
  "person_outfit_type": "separates",
  "person_confidence": 0.95,
  "product_category": "top",
  "product_confidence": 0.95,
  "reason": "Person wears separate top and trousers."
}}
"""

    try:

        response = gemini_client.models.generate_content(

            model=GEMINI_MODEL,

            contents=[
                prompt,

                types.Part.from_bytes(
                    data=person_bytes,
                    mime_type="image/jpeg"
                ),

                "IMAGE 1: PERSON PHOTO",

                types.Part.from_bytes(
                    data=clothing_bytes,
                    mime_type="image/jpeg"
                ),

                "IMAGE 2: PRODUCT PHOTO"
            ],

            config=types.GenerateContentConfig(
                temperature=0,
                response_mime_type="application/json"
            )
        )

        if not response.text:
            raise ValueError("Empty Gemini response.")

        analysis = json.loads(response.text)

        print("GEMINI IMAGE ANALYSIS:", analysis)

        return analysis

    except Exception as error:

        print("GEMINI ERROR:", repr(error))

        raise ModelError(
            "Image analysis is temporarily unavailable. "
            "Please try again later."
        )


# ==================================================
# 8. CHECK IMAGE COMPATIBILITY
# ==================================================

def check_compatibility(
    analysis,
    selected_category
):

    person_type = analysis.get(
        "person_outfit_type"
    )

    product_type = analysis.get(
        "product_category"
    )

    try:

        person_confidence = float(
            analysis.get("person_confidence", 0)
        )

        product_confidence = float(
            analysis.get("product_confidence", 0)
        )

    except (TypeError, ValueError):

        return False, "Image analysis was inconclusive."

    # Reject unclear classifications.

    if person_type not in ["one_piece", "separates"]:

        return False, (
            "We couldn't clearly identify the outfit "
            "in your model photo. Please upload a clearer photo."
        )

    if product_type not in ["top", "bottom", "one_piece"]:

        return False, (
            "We couldn't identify the uploaded garment. "
            "Please upload a clearer product image."
        )

    # Reject low-confidence predictions.

    if (
        person_confidence < CONFIDENCE_THRESHOLD
        or product_confidence < CONFIDENCE_THRESHOLD
    ):

        return False, (
            "The clothing category is uncertain. "
            "Please upload clearer images."
        )

    # Check product against selected category.

    expected_product = PRODUCT_CATEGORY_MAP[
        selected_category
    ]

    if product_type != expected_product:

        return False, (
            f"You selected {selected_category}, but the "
            f"uploaded product appears to be a "
            f"{product_type.replace('_', ' ')}. "
            "Please select the correct category."
        )

    # Separate garments require a person wearing separates.

    if (
        selected_category in ["Top", "Bottom"]
        and person_type == "one_piece"
    ):

        return False, (
            "Your model photo appears to show a one-piece outfit. "
            "Please upload a model wearing separate top and bottom "
            "clothing to try on a Top or Bottom."
        )

    return True, "Images are compatible."


# ==================================================
# 9. SAVE GENERATED IMAGE
# ==================================================

def save_generated_image(image):

    filename = f"{uuid.uuid4().hex}.png"

    destination = os.path.join(
        GENERATED_FOLDER,
        filename
    )

    if isinstance(image, Image.Image):

        image.convert("RGB").save(destination, format="PNG")

    elif isinstance(image, dict):

        image_path = (
            image.get("path")
            or image.get("url")
        )

        if not image_path:
            raise ModelError("Invalid generated image response.")

        return save_generated_image(image_path)

    elif isinstance(image, str):

        if image.startswith(("https://", "http://")):

            response = requests.get(
                image,
                timeout=60
            )

            response.raise_for_status()

            with open(destination, "wb") as file:
                file.write(response.content)

        elif os.path.isfile(image):

            with Image.open(image) as generated:
                generated.convert("RGB").save(
                    destination,
                    format="PNG"
                )

        else:

            raise ModelError(
                "Generated image file was not found."
            )

    else:

        raise ModelError(
            "Unsupported generated image format."
        )

    return f"/static/generated/{filename}"


# ==================================================
# 10. IDM-VTON: TOP AND ONE-PIECE
# ==================================================

def generate_with_idm(
    person_path,
    clothing_path,
    category,
    gender
):

    try:

        client = Client(
            IDM_SPACE_ID,
            token=HF_TOKEN if HF_TOKEN else None
        )

        person_image_data = {
            "background": handle_file(person_path),
            "layers": [],
            "composite": None
        }

        garment_description = CATEGORIES[category][gender]

        result = client.predict(

            person_image_data,

            handle_file(clothing_path),

            garment_description,

            True,       # Automatic mask

            False,      # Automatic crop

            30,         # Denoising steps

            42,         # Seed

            api_name="/tryon"
        )

        if not result or result[0] is None:

            raise ModelError(
                "IDM-VTON did not return a generated image."
            )

        generated_image = result[0]

        result_url = save_generated_image(
            generated_image
        )

        return result_url

    except ModelError:
        raise

    except Exception as error:

        print("IDM-VTON ERROR:", repr(error))

        if "queue" in str(error).lower():

            raise ModelError(
                "IDM-VTON is busy. Please try again later."
            )

        raise ModelError(
            "IDM-VTON generation failed. Please try again."
        )


# ==================================================
# 11. LEFFA: BOTTOM
# ==================================================

def generate_with_leffa(
    person_path,
    clothing_path
):

    try:

        endpoint = f"{LEFFA_SPACE_URL}/tryon"

        person_mime = (
            "image/png"
            if person_path.lower().endswith(".png")
            else "image/jpeg"
        )

        clothing_mime = (
            "image/png"
            if clothing_path.lower().endswith(".png")
            else "image/jpeg"
        )

        with open(person_path, "rb") as person_file, \
             open(clothing_path, "rb") as clothing_file:

            files = {

                "person_image": (
                    os.path.basename(person_path),
                    person_file,
                    person_mime
                ),

                "garment_image": (
                    os.path.basename(clothing_path),
                    clothing_file,
                    clothing_mime
                )
            }

            data = {

                "category": "lower",

                "garment_is_worn": "false",

                "request_hash": uuid.uuid4().hex,

                "steps": "30",

                "scale": "2.5",

                "seed": "42"
            }

            response = requests.post(
                endpoint,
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

            print("LEFFA ERROR:", result)

            if error_code == "NO_PERSON_DETECTED":

                raise ModelError(
                    "Leffa could not detect a full-body person. "
                    "Please upload a clearer full-body photo."
                )

            if error_code == "NO_GARMENT_FOUND":

                raise ModelError(
                    "Leffa could not identify the bottom garment. "
                    "Please upload a clearer product image."
                )

            if error_code == "BAD_IMAGE":

                raise ModelError(
                    "Leffa rejected the uploaded image. "
                    "Please upload a valid, clearer image."
                )

            if error_code == "INTERNAL":

                raise ModelError(
                    "Leffa is busy or its free GPU quota "
                    "may have been exhausted."
                )

            raise ModelError(
                result.get(
                    "message",
                    "Leffa generation failed."
                )
            )

        image_data = result.get("image")

        if not image_data or "," not in image_data:

            raise ModelError(
                "Leffa did not return a valid image."
            )

        image_base64 = image_data.split(",", 1)[1]

        image_bytes = base64.b64decode(
            image_base64,
            validate=True
        )

        generated_image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        return save_generated_image(
            generated_image
        )

    except ModelError:
        raise

    except requests.exceptions.Timeout:

        raise ModelError(
            "Leffa took too long to respond. Please try again."
        )

    except Exception as error:

        print("LEFFA ERROR:", repr(error))

        raise ModelError(
            "Leffa generation failed. Please try again later."
        )


# ==================================================
# 12. MAIN VIRTUAL TRY-ON ROUTE
# ==================================================

@app.route("/api/try-on", methods=["POST"])
def try_on():

    person = request.files.get("person_photo")

    clothing = request.files.get("clothing_photo")

    category = request.form.get("category")

    gender = request.form.get("gender")

    if not person or not clothing:

        return jsonify({
            "success": False,
            "error": "Please upload both images."
        }), 400

    if category not in CATEGORIES:

        return jsonify({
            "success": False,
            "error": "Please select a valid clothing category."
        }), 400

    if gender not in ["Men", "Women"]:

        return jsonify({
            "success": False,
            "error": "Please select Men or Women."
        }), 400

    if not GEMINI_API_KEY:

        return jsonify({
            "success": False,
            "error": "Gemini API key is missing."
        }), 500

    person_path = None
    clothing_path = None

    try:

        # STEP 1: Save uploaded files.

        person_path = save_uploaded_image(person)

        clothing_path = save_uploaded_image(clothing)

        # STEP 2: Analyze both images.

        analysis = analyze_images(
            person_path,
            clothing_path,
            category
        )

        # STEP 3: Validate compatibility.

        compatible, message = check_compatibility(
            analysis,
            category
        )

        if not compatible:

            return jsonify({
                "success": False,
                "error": message
            }), 400

        # STEP 4: Route to the correct model.

        if category in ["Top", "One-piece"]:

            print("MODEL SELECTED: IDM-VTON")

            result_url = generate_with_idm(
                person_path,
                clothing_path,
                category,
                gender
            )

            model_used = "IDM-VTON"

        elif category == "Bottom":

            print("MODEL SELECTED: LEFFA")

            result_url = generate_with_leffa(
                person_path,
                clothing_path
            )

            model_used = "Leffa"

        else:

            raise ModelError(
                "Unsupported clothing category."
            )

        # STEP 5: Return the generated image.

        return jsonify({
            "success": True,
            "result_url": result_url,
            "model": model_used
        })

    except ValueError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except ValidationError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 503

    except ModelError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 503

    except Exception as error:

        print("VIRTUAL TRY-ON ERROR:", repr(error))

        return jsonify({
            "success": False,
            "error": "Something went wrong. Please try again."
        }), 500

    finally:

        # STEP 6: Remove temporary uploads.

        for path in [person_path, clothing_path]:

            if path and os.path.exists(path):
                os.remove(path)


# ==================================================
# 13. RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(debug=True)






