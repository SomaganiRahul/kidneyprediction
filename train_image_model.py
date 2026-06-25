"""
Train an image classification model (EfficientNetB0 transfer learning) for kidney disease imaging.

Expect directory structure:
data/
  train/
    disease/
    normal/
  val/
    disease/
    normal/

Usage:
python train_image_model.py --data_dir data --epochs 10 --batch_size 16

This script saves the model to models/model.h5
"""

import argparse
import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam


def build_and_train(data_dir, epochs=10, batch_size=16, img_size=(224, 224)):
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')

    train_aug = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.05,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode='nearest'
    )

    val_aug = ImageDataGenerator()

    train_gen = train_aug.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    val_gen = val_aug.flow_from_directory(
        val_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical'
    )

    base_model = tf.keras.applications.EfficientNetB0(weights='imagenet', include_top=False, input_shape=img_size + (3,))
    base_model.trainable = False

    inputs = layers.Input(shape=img_size + (3,))
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    # number of classes from generator
    num_classes = train_gen.num_classes
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])

    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs
    )

    # Optional fine-tuning
    base_model.trainable = True
    model.compile(optimizer=Adam(1e-5), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=int(epochs/2)
    )

    os.makedirs('models', exist_ok=True)
    model.save(os.path.join('models', 'model.h5'))

    # Save class indices mapping so inference can reuse the same ordering
    import json
    class_indices = train_gen.class_indices
    with open(os.path.join('models', 'class_indices.json'), 'w') as fh:
        json.dump(class_indices, fh)

    print('Saved image model to models/model.h5 and class mapping to models/class_indices.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data', help='Data directory with train/val folders')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)
    args = parser.parse_args()

    build_and_train(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)