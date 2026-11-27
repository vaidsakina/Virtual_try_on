import os
import time
import base64
import io
import requests

from flask import Flask, request, jsonify, render_template
from dotenv import load_dotenv
from PIL import Image

load_dotenv()

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

API_KEY = os.getenv("GEMINI_API_KEY")

RUN_URL = "https://api.fashn.ai/v1/run"
STATUS_URL = "https://api.fashn.ai/v1/status/"

ALLOWED_FORMATS = {"JPEG", "PNG"}


@app.route("/")
def home():
    return render_template("virtual_try_on.html")


def image_to_data_uri(file):
    image = Image.open(file.stream)
    image.verify()

    file.stream.seek(0)
    image = Image.open(file.stream)

    if image.format not in ALLOWED_FORMATS:
        raise ValueError("Only JPG and PNG images are allowed.")

    file.stream.seek(0)
    image_bytes = file.read()

    encoded = base64.b64encode(image_bytes).decode("utf-8")

    mime_type = (
        "image/jpeg" if image.format == "JPEG"
        else "image/png"
    )

    return f"data:{mime_type};base64,{encoded}"


@app.route("/api/try-on", methods=["POST"])
def try_on():

    if not API_KEY:
        return jsonify({
            "success": False,
            "error": "API key is not configured."
        }), 500

    person = request.files.get("person_photo")
    clothing = request.files.get("clothing_photo")

    if not person or not clothing:
        return jsonify({
            "success": False,
            "error": "Please upload both images."
        }), 400

    if person.content_length and person.content_length > 6 * 1024 * 1024:
        return jsonify({"success": False, "error": "Person image is too large."}), 400

    if clothing.content_length and clothing.content_length > 6 * 1024 * 1024:
        return jsonify({"success": False, "error": "Clothing image is too large."}), 400

    try:
        person_data = image_to_data_uri(person)
        clothing_data = image_to_data_uri(clothing)

        payload = {
            "model_name": "tryon-v1.6",
            "inputs": {
                "model_image": person_data,
                "garment_image": clothing_data,
                "category": "auto",
                "mode": "balanced",
                "output_format": "jpeg",
                "num_samples": 1,
                "return_base64": False,
                "moderation_level": "conservative"
            }
        }

        headers = {
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json"
        }

        response = requests.post(
            RUN_URL,
            json=payload,
            headers=headers,
            timeout=60
        )

        response.raise_for_status()
        result = response.json()

        prediction_id = result.get("id")

        if not prediction_id:
            raise Exception("AI service did not return a prediction ID.")

        # Check prediction status
        for _ in range(30):

            status_response = requests.get(
                STATUS_URL + prediction_id,
                headers=headers,
                timeout=30
            )

            status_response.raise_for_status()
            status_data = status_response.json()

            status = status_data.get("status")

            if status == "completed":
                output = status_data.get("output")

                if not output:
                    raise Exception("No generated image was returned.")

                return jsonify({
                    "success": True,
                    "result_url": output[0]
                })

            if status in ["failed", "error"]:
                raise Exception(
                    status_data.get("error", "AI generation failed.")
                )

            time.sleep(2)

        raise Exception("Generation timed out. Please try again.")

    except ValueError as error:
        return jsonify({
            "success": False,
            "error": str(error)
        }), 400

    except requests.RequestException:
        return jsonify({
            "success": False,
            "error": "Could not connect to the AI service."
        }), 502

    except Exception as error:
        print("ERROR:", error)

        return jsonify({
            "success": False,
            "error": str(error)
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
