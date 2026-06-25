import os
import argparse
import numpy as np
from PIL import Image


def load_and_preprocess(fp, size=(224, 224)):
    img = Image.open(fp).convert('RGB')
    img = img.resize(size)
    x = np.array(img)
    try:
        from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess
        x = eff_preprocess(x)
    except Exception:
        x = x / 255.0
    return np.expand_dims(x, 0)


def main(model_path, dataset_dir, max_per_class=500):
    try:
        import tensorflow as tf
    except Exception as e:
        print('TensorFlow import failed:', e)
        return

    if not os.path.exists(model_path):
        print('Model not found at', model_path)
        return

    model = tf.keras.models.load_model(model_path)
    print('Loaded model:', model_path)

    # Look for class folders
    class_labels = ['Normal', 'Cyst', 'Tumor', 'Stone']
    files = []
    labels = []
    for i, lbl in enumerate(class_labels):
        d = os.path.join(dataset_dir, lbl)
        if not os.path.isdir(d):
            print('Warning: missing class folder', d)
            continue
        cnt = 0
        for fn in os.listdir(d):
            if fn.lower().endswith(('.png', '.jpg', '.jpeg')):
                files.append(os.path.join(d, fn))
                labels.append(i)
                cnt += 1
                if cnt >= max_per_class:
                    break

    if len(files) == 0:
        print('No images found in dataset_dir:', dataset_dir)
        return

    print('Evaluating', len(files), 'images')

    y_true = []
    y_pred = []
    probs = []

    for fp, t in zip(files, labels):
        try:
            x = load_and_preprocess(fp)
            pred = model.predict(x)
            preds = np.array(pred[0]).flatten()
            if preds.size == 1:
                p_idx = 1 if preds[0] >= 0.5 else 0
                p_prob = float(preds[0])
            elif preds.size == 2:
                p_idx = 1 if preds[1] >= 0.5 else 0
                p_prob = float(preds[p_idx])
            else:
                p_idx = int(np.argmax(preds))
                p_prob = float(preds[p_idx])

            y_true.append(t)
            y_pred.append(p_idx)
            probs.append(p_prob)
        except Exception as e:
            print('Failed on', fp, '->', e)

    num_classes = len(class_labels)
    conf = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t < num_classes and p < num_classes:
            conf[t, p] += 1

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc = correct / len(y_true) if y_true else 0.0
    print('\nOverall accuracy: {:.2f}%'.format(acc * 100))
    print('\nConfusion matrix (rows=true, cols=pred):')
    print(conf)

    for i, lbl in enumerate(class_labels):
        tp = conf[i, i]
        fn = conf[i].sum() - tp
        fp = conf[:, i].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        print(f'Class {lbl}: precision={prec:.2f}, recall={rec:.2f}, support={conf[i].sum()}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='models/model.h5')
    p.add_argument('--data', default=os.path.join('CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone', 'CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone'))
    p.add_argument('--max', type=int, default=500)
    args = p.parse_args()
    main(args.model, args.data, args.max)
