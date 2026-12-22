"""Train and validate a two-class activity recognition neural network."""
import argparse
import csv
from common import CLASSES, DATASET, MODEL, OUTPUT, TARGETS, dataset_counts


def load_data(split, estimator):
    import cv2
    import numpy as np
    from common import images
    from pose import features, flip
    x, y = [], []
    for index, label in enumerate(CLASSES):
        for path in images(DATASET / split / label):
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"Cannot read image: {path}")
            keypoints = estimator.extract(frame)
            x.append(features(keypoints))
            y.append(index)
            if split == "train":
                # Mirrored poses are created only from training images.
                x.append(features(flip(keypoints)))
                y.append(index)
    return np.asarray(x), np.asarray(y)


def make_model(tf, x):
    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input(shape=(x.shape[1],)),
        layers.Normalization(mean=x.mean(axis=0), variance=x.var(axis=0) + 0.001),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.25),
        layers.Dense(16, activation="relu"),
        layers.Dense(len(CLASSES), activation="softmax")
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def save_results(history, val_loss, val_accuracy, matrix, architecture):
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "training_history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "accuracy", "val_accuracy", "loss", "val_loss"])
        for i in range(len(history["loss"])):
            writer.writerow([i + 1, history["accuracy"][i], history["val_accuracy"][i],
                             history["loss"][i], history["val_loss"][i]])
    with (OUTPUT / "results.txt").open("w", encoding="utf-8") as file:
        file.write(f"Model: {architecture}\nValidation accuracy: {val_accuracy:.2%}\n"
                   f"Validation loss: {val_loss:.4f}\n"
                   f"Confusion matrix (rows actual, columns predicted; {', '.join(CLASSES)}):\n"
                   f"{matrix}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(epochs, history["accuracy"], "o-", label="Training")
    axes[0].plot(epochs, history["val_accuracy"], "o-", label="Validation")
    axes[0].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.05))
    axes[1].plot(epochs, history["loss"], "o-", label="Training")
    axes[1].plot(epochs, history["val_loss"], "o-", label="Validation")
    axes[1].set(title="Loss", xlabel="Epoch", ylabel="Loss")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "training_graph.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epochs must be at least 1.")

    counts = dataset_counts()
    for (split, label), count in counts.items():
        print(f"{split}/{label}: {count} images (target {TARGETS[split]})")
    if any(count < 2 for count in counts.values()):
        raise SystemExit("Dataset incomplete. Collect images first (see README.md).")
    if any(count != TARGETS[split] for (split, _), count in counts.items()):
        print("Note: Aim for 80 training + 20 validation images for each class.")

    import tensorflow as tf
    from pose import PoseEstimator
    tf.keras.utils.set_random_seed(42)
    estimator = PoseEstimator()
    print("Extracting body keypoints from training and validation images...")
    x, y = load_data("train", estimator)
    val_x, val_y = load_data("val", estimator)

    model = make_model(tf, x)
    architecture = "MoveNet Lightning + dense neural network"
    print("Training:", architecture)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)
    history = model.fit(x, y, validation_data=(val_x, val_y), epochs=args.epochs,
                        batch_size=16, callbacks=[early_stop], verbose=2)
    loss, accuracy = model.evaluate(val_x, val_y, verbose=0)
    model.save(MODEL)
    predicted = tf.argmax(model.predict(val_x, verbose=0), axis=1)
    matrix = tf.math.confusion_matrix(val_y, predicted, num_classes=len(CLASSES)).numpy()
    save_results(history.history, loss, accuracy, matrix, architecture)
    print(f"Validation accuracy: {accuracy:.2%}")
    print(f"Saved: {MODEL}")
    print(f"Training results: {OUTPUT}")


if __name__ == "__main__":
    main()
