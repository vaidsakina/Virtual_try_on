import os
import uuid
import shutil
import tempfile

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from PIL import Image
from gradio_client import Client, handle_file

load_dotenv()

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

HF_TOKEN = os.getenv("HF_TOKEN")
SPACE_ID = os.getenv("SPACE_ID")

GENERATED_FOLDER = os.path.join(
    app.static_folder,
    "generated"
)

os.makedirs(GENERATED_FOLDER, exist_ok=True)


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


@app.route("/")
def home():
    return render_template("virtual_try_on.html")


def save_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file.stream)
    image.verify()

    uploaded_file.stream.seek(0)

    image = Image.open(uploaded_file.stream)

    if image.format not in ["JPEG", "PNG"]:
        raise ValueError(
            "Only JPG and PNG images are allowed."
        )

    extension = (
        ".jpg" if image.format == "JPEG" else ".png"
    )

    temp_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=extension
    )

    uploaded_file.stream.seek(0)

    temp_file.write(uploaded_file.read())
    temp_file.close()

    return temp_file.name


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

    if not SPACE_ID:
        return jsonify({
            "success": False,
            "error": "Hugging Face Space ID is missing in .env."
        }), 500

    person_path = None
    clothing_path = None

    try:

        # Save uploaded images temporarily.
        person_path = save_uploaded_image(person)
        clothing_path = save_uploaded_image(clothing)

        # Connect to the duplicated IDM-VTON Space.
        client = Client(
            SPACE_ID,
            token=HF_TOKEN if HF_TOKEN else None
        )

        # Prepare the person image for IDM-VTON.
        person_image_data = {
            "background": handle_file(person_path),
            "layers": [],
            "composite": None
        }

        # Generate the garment description.
        garment_description = CATEGORIES[category][gender]

        # Call the modified Hugging Face Space.
        result = client.predict(
            person_image_data,
            handle_file(clothing_path),
            garment_description,
            category,
            True,
            False,
            30,
            42,
            api_name="/tryon"
        )

        # Extract the generated image.
        generated_image = result[0]

        if isinstance(generated_image, dict):
            generated_image = (
                generated_image.get("path")
                or generated_image.get("url")
            )

        if not generated_image:
            raise Exception(
                "No generated image was returned."
            )

        # Save the result locally if Gradio returns a file path.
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

            if isinstance(generated_image, Image.Image):
                generated_image.save(destination)

            else:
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

        error_text = str(error).lower()

        if "queue is full" in error_text:

            message = (
                "The AI server is currently busy. "
                "Please try again later."
            )

            status_code = 503

        elif (
            "one-piece outfit" in error_text
            or "one piece outfit" in error_text
        ):

            message = (
                "Your photo appears to show a one-piece outfit. "
                "Please upload a photo with separate top and bottom clothing."
            )

            status_code = 400

        else:

            message = (
                "Virtual try-on failed. Please try again."
            )

            status_code = 500

        return jsonify({
            "success": False,
            "error": message
        }), status_code

    finally:

        # Remove temporary uploaded images.
        for path in [person_path, clothing_path]:

            if path and os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    app.run(debug=True)






