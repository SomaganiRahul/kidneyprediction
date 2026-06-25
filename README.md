# Kidney Disease Prediction System

This project provides a web interface to predict kidney disease from:
- Clinical/tabular data (form inputs)
- Medical images (CT/ultrasound/X-ray)

Requirements

- Python 3.8+
- Install dependencies:

```bash
pip install -r requirements.txt
```

Train clinical model

The clinical training script uses a subset of numeric features that match the web form and saves a preprocessing+model pipeline to `clinical_pipeline.pkl`.

```bash
python train_model.py
```

Train image model (optional)

Prepare a dataset in the structure:

```
data/
  train/
    disease/
    normal/
  val/
    disease/
    normal/
```

Then train (example):

```bash
python train_image_model.py --data_dir data --epochs 10 --batch_size 16
```

This will save `models/model.h5`.

Run the app

```bash
python app.py
```

Open http://127.0.0.1:5000/ and use the Clinical or Image tabs.

Notes

- The clinical pipeline file `clinical_pipeline.pkl` must exist for clinical predictions.
- The image model is optional; place `models/model.h5` in the `models/` folder to enable image predictions.
- For improved accuracy, train the image model on a sufficiently large, high-quality dataset and tune the clinical model hyperparameters.

