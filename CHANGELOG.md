# Changelog

## First GitHub version

Changes from the original [Hugging Face Space](https://huggingface.co/spaces/aamirk4560/Animal_Classifier):

- ResNet50 is loaded once. Before, it was loaded again for every photo.
- Fixed the crash on PNG images with transparency and on grayscale images.
- The model is stored as plain arrays, so it no longer depends on one scikit-learn version. The data is unchanged.
- Added the closest matches, a low-confidence warning and tests.
- The Space "test" was an unfinished Gradio version of this app with an empty model file, so it was left out.
