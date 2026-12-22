# Dataset source

Ma, Wentao; Liang, Shuang (2021), “POLAR: Posture-level Action Recognition
Dataset”, Mendeley Data, V1, DOI: 10.17632/hvnsh7rwz7.1.

Original dataset: https://data.mendeley.com/datasets/hvnsh7rwz7/1

License: Creative Commons Attribution 4.0 International
(https://creativecommons.org/licenses/by/4.0/).

Subset source: https://huggingface.co/datasets/mathewsaji/POLAR-Posture-Level-Action-Recognition-Dataset
(`cropped.zip`, person crops of the original annotated photographs).

This project selects 80 training and 20 validation images for each of the standing
and walking classes from their respective supplied splits. It preserves the
source class labels. To favor full-person crops, it selects portrait crops at least
120 pixels tall with a height-to-width ratio of at least 2.3 from a broader
candidate pool. It resizes large images proportionally (maximum 640 pixels)
and re-encodes them as JPEG. The selected source archive entry for every local
image is listed in `manifest.csv`. Other POLAR classes are not included.

These research dataset photographs may include third-party marks or rights;
retain the original attribution and use them in accordance with applicable terms.
