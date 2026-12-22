"""Animal classification with ResNet50 features and k-nearest neighbours.

ResNet50 turns a photo into 2048 numbers. The photo gets the label that is most
common among its closest matches in a set of 4,320 labelled reference photos.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.neighbors import KNeighborsClassifier

FEATURES_FILE = Path(__file__).parent / "model" / "reference_features.npz"
NEIGHBOURS = 5


@lru_cache(maxsize=1)
def load_knn() -> tuple[KNeighborsClassifier, np.ndarray]:
    with np.load(FEATURES_FILE) as data:
        knn = KNeighborsClassifier(n_neighbors=NEIGHBOURS).fit(data["features"], data["labels"])
        return knn, data["class_names"]


@lru_cache(maxsize=1)
def load_resnet():
    from tensorflow.keras.applications.resnet50 import ResNet50

    return ResNet50(weights="imagenet", include_top=False, pooling="avg")


def extract_features(image: Image.Image) -> np.ndarray:
    from tensorflow.keras.applications.resnet50 import preprocess_input

    # Phone photos can be rotated by metadata, and PNGs can have transparency.
    image = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224))
    batch = np.asarray(image, dtype=np.float32)[np.newaxis]
    return load_resnet().predict(preprocess_input(batch.copy()), verbose=0)


def rank_classes(features: np.ndarray) -> list[tuple[str, float]]:
    """Return (animal, share of neighbours) pairs, most likely first."""
    knn, class_names = load_knn()
    shares = knn.predict_proba(features)[0]
    order = np.argsort(-shares, kind="stable")
    return [(str(class_names[knn.classes_[i]]), float(shares[i])) for i in order if shares[i] > 0]


def classify(image: Image.Image) -> list[tuple[str, float]]:
    return rank_classes(extract_features(image))
