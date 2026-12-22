# 🐾 Animal Classifier

A Streamlit app that recognises 90 kinds of animals in photos, using ResNet50 features and a k-nearest neighbours classifier.

## Features

- Recognises 90 animals, from antelope to zebra
- Shows how many of the closest matches agree, and warns when they do not

## How it works

A ResNet50 network, pre-trained on ImageNet, turns a photo into 2,048 numbers. The app then finds the 5 most similar photos among 4,320 labelled reference photos, and the most common label wins.

In a leave-one-out check, where each reference photo is classified using only the others, the accuracy is **78.6%** across the 90 classes.

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aamirk4560/animal-classifier.git
cd animal-classifier
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `classifier.py` | Feature extraction and classification |
| `model/reference_features.npz` | Features and labels of the reference photos |
| `test_classifier.py` | Tests |

## Tests

```bash
pip install pytest
python -m pytest
```

## Limitations

- It always answers with one of the 90 animals, even for a photo without an animal.
- The original training photos are not included, only their features.
- The first prediction downloads the ResNet50 weights (about 95 MB).

## Author

Aamir Ali ([@Aamirk4560](https://github.com/Aamirk4560))
