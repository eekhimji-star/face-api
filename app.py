from flask import Flask, request, jsonify
import face_recognition
from PIL import Image, ImageOps, ImageEnhance
import numpy as np
import tempfile
import os
import json
import gc

app = Flask(__name__)

# ---------------- CONFIG ----------------
FACE_TOLERANCE = 0.55
MAX_UPLOAD_SIZE = 1600
PROCESS_SIZE = 480


# ---------------- HELPERS ----------------
def load_image(file):
    img = Image.open(file)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


def resize_image(img):
    if img.size[0] > PROCESS_SIZE or img.size[1] > PROCESS_SIZE:
        img.thumbnail((PROCESS_SIZE, PROCESS_SIZE), Image.Resampling.LANCZOS)
    return img


def enhance_image(img):
    img = ImageEnhance.Brightness(img).enhance(1.05)
    img = ImageEnhance.Contrast(img).enhance(1.2)
    return img


def detect_and_encode(img_array):
    face_locations = face_recognition.face_locations(
        img_array,
        model="hog",
        number_of_times_to_upsample=1
    )

    if not face_locations:
        return None, "No face detected"

    encoding = face_recognition.face_encodings(
        img_array,
        [face_locations[0]],
        num_jitters=1
    )

    if not encoding:
        return None, "Face encoding failed"

    return encoding[0], None


# ---------------- FACE ENROLL ----------------
@app.route('/encode-face', methods=['POST'])
def encode_face():
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'Image file required'}), 400

    img = None
    img_array = None

    try:
        img = load_image(request.files['image'])

        # Hard size limit
        if img.size[0] > MAX_UPLOAD_SIZE or img.size[1] > MAX_UPLOAD_SIZE:
            img.thumbnail((MAX_UPLOAD_SIZE, MAX_UPLOAD_SIZE), Image.Resampling.LANCZOS)

        img = resize_image(img)
        img = enhance_image(img)

        img_array = np.array(img)

        encoding, error = detect_and_encode(img_array)

        if error:
            return jsonify({'success': False, 'error': error}), 400

        return jsonify({
            'success': True,
            'encoding': encoding.tolist()
        }), 200

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

    finally:
        if img:
            img.close()
        if img_array is not None:
            del img_array
        gc.collect()


# ---------------- FACE VERIFY ----------------
@app.route('/verify-face', methods=['POST'])
def verify_face():
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'Image file required'}), 400

    if 'enrollments' not in request.form:
        return jsonify({'success': False, 'error': 'Enrollments missing'}), 400

    img = None
    img_array = None

    try:
        img = load_image(request.files['image'])
        img = resize_image(img)
        img = enhance_image(img)

        img_array = np.array(img)

        test_encoding, error = detect_and_encode(img_array)

        if error:
            return jsonify({
                'success': True,
                'match': False,
                'user_id': None
            }), 200

        enrollments = json.loads(request.form['enrollments'])

        known_encodings = []
        known_user_ids = []

        for e in enrollments:
            known_encodings.append(np.array(json.loads(e['face_encoding'])))
            known_user_ids.append(e['user_id'])

        results = face_recognition.compare_faces(
            known_encodings,
            test_encoding,
            tolerance=FACE_TOLERANCE
        )

        for i, match in enumerate(results):
            if match:
                return jsonify({
                    'success': True,
                    'match': True,
                    'user_id': known_user_ids[i]
                }), 200

        return jsonify({
            'success': True,
            'match': False,
            'user_id': None
        }), 200

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

    finally:
        if img:
            img.close()
        if img_array is not None:
            del img_array
        gc.collect()


# ---------------- RUN ----------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(
        host="0.0.0.0",
        port=port
    )