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

SPACE_ID = "yisol/IDM-VTON"

GENERATED_FOLDER = os.path.join(
    app.static_folder, "generated"
)

os.makedirs(GENERATED_FOLDER, exist_ok=True)


@app.route("/")
def home():
    return render_template("virtual_try_on.html")


def save_uploaded_image(uploaded_file):

    image = Image.open(uploaded_file.stream)
    image.verify()

    uploaded_file.stream.seek(0)

    image = Image.open(uploaded_file.stream)

    if image.format not in ["JPEG", "PNG"]:
        raise ValueError("Only JPG and PNG images are allowed.")

    extension = ".jpg" if image.format == "JPEG" else ".png"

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

    if not person or not clothing:
        return jsonify({
            "success": False,
            "error": "Please upload both images."
        }), 400

    person_path = None
    clothing_path = None

    try:

        # Save uploaded images temporarily
        person_path = save_uploaded_image(person)
        clothing_path = save_uploaded_image(clothing)

        # Connect to IDM-VTON
        client = Client(
            SPACE_ID,
            token=HF_TOKEN if HF_TOKEN else None
        )

        # IDM-VTON person image format
        person_image_data = {
            "background": handle_file(person_path),
            "layers": [],
            "composite": None
        }

        # Generate virtual try-on result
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

        # Extract generated image
        generated_image = result[0]

        if isinstance(generated_image, dict):
            generated_image = (
                generated_image.get("path")
                or generated_image.get("url")
            )

        if not generated_image:
            raise Exception("No generated image was returned.")

        # Save generated image
        if isinstance(generated_image, str) and generated_image.startswith("http"):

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

        if "Queue is full" in str(error):

            return jsonify({
                "success": False,
                "error": "The AI server is currently busy. Please try again later."
            }), 503

        return jsonify({
            "success": False,
            "error": "Virtual try-on failed. Please try again."
        }), 500

    finally:

        # Delete temporary uploaded images
        for path in [person_path, clothing_path]:

            if path and os.path.exists(path):
                os.remove(path)


if __name__ == "__main__":
    app.run(debug=True)







