import os
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
import numpy as np
import joblib

# Try to import TensorFlow and PIL when available
try:
    import tensorflow as tf
    from PIL import Image
    from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
    TF_AVAILABLE = True
except Exception:
    TF_AVAILABLE = False


app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET', 'change-me')

# Paths
MODEL_DIR = os.path.join(app.root_path, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)
CLINICAL_PIPELINE_PATH = os.path.join(app.root_path, 'clinical_pipeline.pkl')
IMAGE_MODEL_PATH = os.path.join(MODEL_DIR, 'model.h5')

# Upload configuration
UPLOAD_FOLDER = os.path.join(app.root_path, 'static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# Load models if available
def load_clinical_pipeline():
    if os.path.exists(CLINICAL_PIPELINE_PATH):
        try:
            return joblib.load(CLINICAL_PIPELINE_PATH)
        except Exception:
            return None
    return None


def load_image_model():
    if TF_AVAILABLE and os.path.exists(IMAGE_MODEL_PATH):
        try:
            return tf.keras.models.load_model(IMAGE_MODEL_PATH)
        except Exception:
            return None
    return None


clinical_pipeline = load_clinical_pipeline()
image_model = load_image_model()
# Load class labels mapping if available
IMAGE_CLASS_LABELS = None
try:
    import json
    class_map_path = os.path.join(MODEL_DIR, 'class_indices.json')
    if os.path.exists(class_map_path):
        with open(class_map_path, 'r') as fh:
            class_indices = json.load(fh)
        # invert to list where index->label
        inv = {int(v): k for k, v in class_indices.items()}
        IMAGE_CLASS_LABELS = [inv[i] for i in range(len(inv))]
except Exception:
    IMAGE_CLASS_LABELS = None


@app.route('/')
def dashboard():
    status = {
        'clinical_model': bool(clinical_pipeline),
        'image_model': bool(image_model) and TF_AVAILABLE,
        'tf_available': TF_AVAILABLE,
    }
    return render_template('dashboard.html', status=status)


@app.route('/clinical')
def clinical():
    return render_template('clinical_prediction.html')


@app.route('/image')
def image():
    return render_template('image_prediction.html')


@app.route('/predict', methods=['POST'])
def predict():
    # Read and validate form inputs
    try:
        vals = [
            float(request.form.get(k, 0))
            for k in ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo']
        ]
    except Exception:
        flash('Invalid input values', 'danger')
        return redirect(url_for('clinical'))

    features = np.array([vals])

    if clinical_pipeline is None:
        flash('Clinical model not available. Upload `clinical_pipeline.pkl` via admin.', 'warning')
        return redirect(url_for('clinical'))

    pred = clinical_pipeline.predict(features)[0]
    try:
        prob = float(clinical_pipeline.predict_proba(features)[0][1])
    except Exception:
        prob = 1.0 if pred == 1 else 0.0

    result = 'Kidney Disease Detected' if pred == 1 else 'Healthy'
    return render_template('result.html', result=result, probability=round(prob * 100, 2), return_url=url_for('clinical'))


@app.route('/predict_image', methods=['POST'])
def predict_image():
    if 'image' not in request.files:
        flash('No image part', 'danger')
        return redirect(url_for('image'))

    file = request.files['image']
    if file.filename == '':
        flash('No file selected', 'danger')
        return redirect(url_for('image'))

    if not allowed_file(file.filename):
        flash('Unsupported file type', 'danger')
        return redirect(url_for('image'))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    if not TF_AVAILABLE or image_model is None:
        flash('Image model not available. Upload `models/model.h5` via admin.', 'warning')
        return redirect(url_for('image'))

    # Preprocess image
    try:
        img = Image.open(filepath).convert('RGB')
        img = img.resize((224, 224))
        x = np.array(img)
        x = eff_preprocess(x)
        x = np.expand_dims(x, 0)

        pred = image_model.predict(x)
        preds = np.array(pred[0]).flatten()

        # Handle different model output shapes:
        # - single sigmoid output -> preds.size == 1
        # - two-output softmax -> preds.size == 2 (use index 1 as 'disease')
        # - multi-class softmax -> preds.size >= 3 (map to class labels)
        if preds.size == 1:
            prob_float = float(preds[0])
            result = 'Kidney Disease Detected' if prob_float >= 0.5 else 'Healthy'
        elif preds.size == 2:
            prob_float = float(preds[1])
            result = 'Kidney Disease Detected' if prob_float >= 0.5 else 'Healthy'
        else:
            class_idx = int(np.argmax(preds))
            if IMAGE_CLASS_LABELS:
                class_labels = IMAGE_CLASS_LABELS
            else:
                class_labels = ['Normal', 'Cyst', 'Tumor', 'Stone']
            result = class_labels[class_idx] if class_idx < len(class_labels) else f'Class {class_idx}'
            prob_float = float(preds[class_idx])

        return render_template('result.html', result=result, probability=round(prob_float * 100, 2), return_url=url_for('image'))
    except Exception:
        flash('Failed to process image', 'danger')
        return redirect(url_for('image'))


@app.route('/admin', methods=['GET', 'POST'])
def admin():
    # Simple admin to upload models
    if request.method == 'POST':
        if 'clinical' in request.files:
            f = request.files['clinical']
            if f and f.filename.endswith('.pkl'):
                f.save(CLINICAL_PIPELINE_PATH)
                # reload
                global clinical_pipeline
                clinical_pipeline = load_clinical_pipeline()
                flash('Clinical pipeline uploaded', 'success')

        if 'image' in request.files:
            f = request.files['image']
            if f and f.filename.endswith('.h5'):
                f.save(IMAGE_MODEL_PATH)
                global image_model
                image_model = load_image_model()
                flash('Image model uploaded', 'success')

        return redirect(url_for('admin'))

    return render_template('about.html')


if __name__ == '__main__':
    app.run(debug=True)