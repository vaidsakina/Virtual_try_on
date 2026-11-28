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

SPACE_ID = "fashn-ai/fashn-vton-1.5"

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

    temp_file.write(uploaded_file.read())

    temp_file.close()

    return temp_file.name


@app.route("/api/try-on", methods=["POST"])
def try_on():

    person = request.files.get("person_photo")

    clothing = request.files.get("clothing_photo")

    category = request.form.get("category", "tops")

    if not person or not clothing:

        return jsonify({
            "success": False,
            "error": "Please upload both images."
        }), 400

    if category not in [
        "tops",
        "bottoms",
        "one-pieces"
    ]:

        return jsonify({
            "success": False,
            "error": "Invalid clothing category."
        }), 400

    person_path = None

    clothing_path = None

    try:

        person_path = save_uploaded_image(person)

        clothing_path = save_uploaded_image(clothing)

        # Connect to Hugging Face
        client = Client(
            SPACE_ID,
            token=HF_TOKEN if HF_TOKEN else None
        )

        # Run Virtual Try-On
        result = client.predict(

            person_image=handle_file(person_path),

            garment_image=handle_file(clothing_path),

            category=category,

            garment_photo_type="flat-lay",

            num_timesteps=50,

            guidance_scale=1.5,

            seed=42,

            segmentation_free=True,

            api_name="/try_on"

        )

        # Extract generated image
        if isinstance(result, (list, tuple)):

            result = result[0]

        if isinstance(result, dict):

            result = (
                result.get("path")
                or result.get("url")
            )

        if not result:

            raise Exception(
                "No generated image was returned."
            )

        # Handle generated image
        if isinstance(result, str) and result.startswith("http"):

            result_url = result

        else:

            filename = f"{uuid.uuid4().hex}.png"

            destination = os.path.join(
                GENERATED_FOLDER,
                filename
            )

            shutil.copyfile(
                result,
                destination
            )

            result_url = (
                f"/static/generated/{filename}"
            )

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

        print(
            "VIRTUAL TRY-ON ERROR:",
            repr(error)
        )

        return jsonify({

            "success": False,

            "error": "Virtual try-on failed. Please try again."

        }), 500


    finally:

        # Remove temporary uploaded images
        for path in [person_path, clothing_path]:

            if path and os.path.exists(path):

                os.remove(path)


if __name__ == "__main__":

    app.run(debug=True)


