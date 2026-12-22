import numpy as np
from PIL import Image

import classifier


def test_reference_data():
    knn, class_names = classifier.load_knn()
    assert knn.n_features_in_ == 2048
    assert len(class_names) == len(knn.classes_) == 90


def test_reference_photo_matches_itself():
    with np.load(classifier.FEATURES_FILE) as data:
        features, label = data["features"][:1], data["class_names"][data["labels"][0]]
    results = classifier.rank_classes(features)
    assert label in dict(results)
    assert abs(sum(share for _, share in results) - 1) < 1e-9


def test_any_image_mode_can_be_classified(monkeypatch):
    class FakeResNet:
        def predict(self, batch, verbose):
            assert batch.shape == (1, 224, 224, 3)
            return np.zeros((1, 2048), dtype=np.float32)

    monkeypatch.setattr(classifier, "load_resnet", FakeResNet)
    for mode in ("RGB", "RGBA", "L", "P"):
        assert classifier.classify(Image.new(mode, (50, 30)))
