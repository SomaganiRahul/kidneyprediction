import os
import numpy as np
from PIL import Image

MODEL_PATH = os.path.join('models', 'model.h5')
DATA_DIR = os.path.join('CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone', 'CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone')
CLASS_LABELS = ['Normal', 'Cyst', 'Tumor', 'Stone']

def load_image(fp, size=(224,224)):
    img = Image.open(fp).convert('RGB')
    img = img.resize(size)
    arr = np.array(img)
    try:
        from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
        arr = eff_preprocess(arr)
    except Exception:
        arr = arr / 255.0
    return np.expand_dims(arr, 0)

def main(n=20):
    try:
        import tensorflow as tf
    except Exception as e:
        print('TensorFlow import failed:', e)
        return

    if not os.path.exists(MODEL_PATH):
        print('Model not found:', MODEL_PATH)
        return

    model = tf.keras.models.load_model(MODEL_PATH)
    tumor_dir = os.path.join(DATA_DIR, 'Tumor')
    if not os.path.isdir(tumor_dir):
        print('Tumor folder missing:', tumor_dir)
        return

    files = [os.path.join(tumor_dir, f) for f in os.listdir(tumor_dir) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    if not files:
        print('No tumor images found')
        return

    files = files[:n]
    for fp in files:
        try:
            x = load_image(fp)
            pred = model.predict(x)
            preds = np.array(pred[0]).flatten()
            if preds.size == 1:
                probs = np.array([1-preds[0], preds[0]])
            elif preds.size == 2:
                probs = preds
            else:
                probs = preds

            top_idx = np.argsort(probs)[::-1][:3]
            top = [(CLASS_LABELS[i] if i < len(CLASS_LABELS) else str(i), float(probs[i])) for i in top_idx]
            print('\nFile:', fp)
            print('Top-3:', top)
        except Exception as e:
            print('Error on', fp, e)

if __name__ == '__main__':
    main(30)
