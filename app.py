import os
import uuid
import shutil
import tempfile

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from PIL import Image, UnidentifiedImageError
from gradio_client import Client, handle_file

load_dotenv()

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

# Hugging Face configuration
HF_TOKEN = os.getenv("HF_TOKEN")
SPACE_ID = "yisol/IDM-VTON"

# Generated images directory
GENERATED_FOLDER = os.path.join(
    app.static_folder,
    "generated"
)

os.makedirs(GENERATED_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("virtual_try_on.html")


def save_uploaded_image(uploaded_file):

    temp_path = None

    try:
        # Verify image
        image = Image.open(uploaded_file.stream)
        image.verify()

        uploaded_file.stream.seek(0)

        # Reopen image and check format
        image = Image.open(uploaded_file.stream)

        if image.format not in ["JPEG", "PNG"]:
            raise ValueError(
                "Only JPG and PNG images are allowed."
            )

        extension = (
            ".jpg" if image.format == "JPEG" else ".png"
        )

        uploaded_file.stream.seek(0)

        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=extension
        )

        temp_path = temp_file.name

        shutil.copyfileobj(
            uploaded_file.stream,
            temp_file
        )

        temp_file.close()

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


@app.route("/api/try-on", methods=["POST"])
def try_on():

    person = request.files.get("person_photo")
    clothing = request.files.get("clothing_photo")

    category = request.form.get("category", "tops")

    # Validate uploaded files
    if not person or not clothing:
        return jsonify({
            "success": False,
            "error": "Please upload both images."
        }), 400

    # Validate category
    if category not in ["tops", "bottoms", "one-pieces"]:
        return jsonify({
            "success": False,
            "error": "Invalid clothing category."
        }), 400

    # Original IDM-VTON Space supports upper-body masking
    if category != "tops":
        return jsonify({
            "success": False,
            "error": (
                "The current IDM-VTON server supports "
                "tops only. Bottoms and one-pieces are "
                "not enabled yet."
            )
        }), 400

    if not HF_TOKEN:
        return jsonify({
            "success": False,
            "error": "Hugging Face token is missing."
        }), 500

    person_path = None
    clothing_path = None

    try:

        # Save uploaded images
        person_path = save_uploaded_image(person)
        clothing_path = save_uploaded_image(clothing)

        # Connect to IDM-VTON
        client = Client(
            SPACE_ID,
            token=HF_TOKEN,
            verbose=False
        )

        # Person image format required by IDM-VTON
        person_image_data = {
            "background": handle_file(person_path),
            "layers": [],
            "composite": None
        }

        # Generate virtual try-on
        result = client.predict(
            person_image_data,
            handle_file(clothing_path),
            "a top",
            True,
            False,
            30,
            42,
            api_name="/tryon"
        )

        if not result:
            raise Exception("No result returned by AI model.")

        generated_image = result[0]

        if isinstance(generated_image, dict):
            generated_image = (
                generated_image.get("path")
                or generated_image.get("url")
            )

        if not generated_image:
            raise Exception("Generated image is missing.")

        # Handle generated image URL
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

            shutil.copyfile(
                generated_image,
                destination
            )

            result_url = f"/static/generated/{filename}"

        return jsonify({
            "success": True,
            "result_url": result_url
        })

    except ValueError as error:

        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except Exception as error:

        print("VIRTUAL TRY-ON ERROR:", repr(error))

        error_message = str(error).lower()

        if (
            "queue is full" in error_message
            or "429" in error_message
        ):
            return jsonify({
                "success": False,
                "error": (
                    "AI server is busy. Please try again later."
                )
            }), 503

        return jsonify({
            "success": False,
            "error": (
                "Virtual try-on failed. Please try again."
            )
        }), 500

    finally:

        # Delete temporary uploaded files
        for path in [person_path, clothing_path]:

            if path and os.path.exists(path):
                os.remove(path)


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Uploaded files are too large. Maximum total size is 12 MB."
    }), 413


if __name__ == "__main__":
    app.run(debug=True)





