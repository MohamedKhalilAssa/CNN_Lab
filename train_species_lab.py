"""Train and evaluate the two flower classifiers from the lab brief."""
import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import classification_report, confusion_matrix

IMG_SIZE = 160
BATCH_SIZE = 32
# Use FAST_LAB_MODE=1 for a trial; the default is the required full split.
FAST_LAB_MODE = os.environ.get("FAST_LAB_MODE", "0") == "1"
BASE_EPOCHS = 5
HEAD_EPOCHS = 4
FINETUNE_EPOCHS = 3
OUTPUT_DIR = Path(__file__).resolve().parent

tf.keras.utils.set_random_seed(42)


def build_baseline_cnn(input_shape, n_classes):
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 255.0)(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="baseline_cnn")


def build_mobilenet_model(input_shape, n_classes):
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape, include_top=False, weights="imagenet"
    )
    base_model.trainable = False
    inputs = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    # Keep batch-normalization statistics in inference mode during fine-tuning.
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenet_v2"), base_model


def compile_model(model, learning_rate):
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])


def evaluate_on_test(model, dataset, labels):
    y_true, y_pred = [], []
    for images, targets in dataset:
        probs = model.predict(images, verbose=0)
        y_true.extend(targets.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())
    indices = list(range(len(labels)))
    matrix = confusion_matrix(y_true, y_pred, labels=indices)
    report = classification_report(y_true, y_pred, labels=indices,
                                   target_names=labels, digits=3, zero_division=0)
    print("Confusion matrix (rows: actual, columns: predicted):\n", matrix)
    print(report)
    # Aggregate both directions for an unordered pair; include ties.
    pairs = [(int(matrix[i, j] + matrix[j, i]), labels[i], labels[j])
             for i in indices for j in range(i + 1, len(labels))]
    max_errors = max(p[0] for p in pairs)
    most_confused = [{"classes": [a, b], "errors": count}
                     for count, a, b in pairs if count == max_errors and count > 0]
    return {
        "test_accuracy": float(np.mean(np.array(y_true) == np.array(y_pred))),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=indices, target_names=labels,
            output_dict=True, zero_division=0),
        "most_confused_pairs": most_confused,
    }


def main():
    splits = (["train[:40%]", "train[40%:55%]", "train[55%:70%]"]
              if FAST_LAB_MODE else
              ["train[:65%]", "train[65%:82.5%]", "train[82.5%:]"])
    (ds_train, ds_val, ds_test), info = tfds.load(
        "tf_flowers", split=splits, with_info=True, as_supervised=True)
    class_names = info.features["label"].names
    print("Species:", class_names)
    counts = np.zeros(len(class_names), dtype=int)
    for _, label in tfds.as_numpy(ds_train):
        counts[int(label)] += 1
    print("Training class counts:", dict(zip(class_names, counts.tolist())))

    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
    ], name="augmentation")

    def prep_base(image, label):
        image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
        return tf.cast(image, tf.float32), label

    def prep_train(image, label):
        image, label = prep_base(image, label)
        return augmentation(image, training=True), label

    train_ds = (ds_train.map(prep_train, num_parallel_calls=tf.data.AUTOTUNE)
                .shuffle(500, seed=42).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
    val_ds = (ds_val.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))
    test_ds = (ds_test.map(prep_base, num_parallel_calls=tf.data.AUTOTUNE)
               .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    start = time.time()
    baseline = build_baseline_cnn((IMG_SIZE, IMG_SIZE, 3), len(class_names))
    compile_model(baseline, 1e-3)
    baseline.fit(train_ds, validation_data=val_ds, epochs=BASE_EPOCHS)
    baseline_time = time.time() - start
    print(f"\n--- Baseline CNN ({baseline_time:.1f} s) ---")
    baseline_results = evaluate_on_test(baseline, test_ds, class_names)
    baseline_results["training_time_seconds"] = baseline_time

    start = time.time()
    mobile, base_model = build_mobilenet_model((IMG_SIZE, IMG_SIZE, 3), len(class_names))
    compile_model(mobile, 1e-3)
    mobile.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS)
    base_model.trainable = True
    for layer in base_model.layers[:-25]:
        layer.trainable = False
    compile_model(mobile, 1e-4)
    mobile.fit(train_ds, validation_data=val_ds, epochs=FINETUNE_EPOCHS)
    mobile_time = time.time() - start
    print(f"\n--- MobileNetV2 ({mobile_time:.1f} s) ---")
    mobile_results = evaluate_on_test(mobile, test_ds, class_names)
    mobile_results["training_time_seconds"] = mobile_time

    # Follow the lab's explicit model-selection rule based on test accuracy.
    best = mobile if mobile_results["test_accuracy"] >= baseline_results["test_accuracy"] else baseline
    best.save(OUTPUT_DIR / "best_plant_species_model.keras")
    (OUTPUT_DIR / "species_labels.json").write_text(
        json.dumps(class_names, indent=2), encoding="utf-8")
    results = {"fast_lab_mode": FAST_LAB_MODE, "splits": splits,
               "class_names": class_names, "training_class_counts": dict(zip(class_names, counts.tolist())),
               "baseline": baseline_results, "mobilenet": mobile_results, "selected_model": best.name}
    (OUTPUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {best.name}, labels and results in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
