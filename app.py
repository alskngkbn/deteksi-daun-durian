import io
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)
CORS(app)

MODEL_PATH = 'mobilenetv2_daun_durian_best.keras'
model = load_model(MODEL_PATH)
CLASS_LABELS = ['bercak', 'hawar', 'sehat']

# Menyajikan index.html langsung dari server agar terhindar dari masalah alamat localhost
@app.route('/')
def home():
    return send_file('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'File gambar tidak ditemukan'}), 400

    file = request.files['file']
    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img = img.resize((224, 224))

    img_array = np.array(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array, verbose=0)[0]
    pred_idx = int(np.argmax(preds))

    probabilities = {
        CLASS_LABELS[i]: round(float(preds[i]) * 100, 2)
        for i in range(len(CLASS_LABELS))
    }

    return jsonify({
        'prediction': CLASS_LABELS[pred_idx],
        'confidence': round(float(preds[pred_idx]) * 100, 2),
        'probabilities': probabilities
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)