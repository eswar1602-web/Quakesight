# Dataset

## Overview

This folder holds everything needed to train the QuakeSight classifier:

- the labelled images
- the train/validation copy of those images
- five Jupyter notebooks, run in order
- the trained weights that the API loads
- two charts that compare training settings

The API (`../app.py`) uses only one file from here:
`earthquake_resnet18_best.pth`. For how the pieces fit together, see the
[project README](../README.md).

## Layout

The counts below come from listing each folder. Every image is a `.jpg`.

| Folder | Images |
| --- | --- |
| `Earthquake/Damaged Building/` | 1,237 |
| `Earthquake/Undamaged Building/` | 1,500 |
| `dataset_split/train/Damaged Building/` | 989 |
| `dataset_split/train/Undamaged Building/` | 1,200 |
| `dataset_split/val/Damaged Building/` | 248 |
| `dataset_split/val/Undamaged Building/` | 300 |

- `Earthquake/` is the source data, with one folder per class: 2,737 images in
  total. The images are overhead views of building roofs. Notebook 1's chart
  titles call the source the "Kaggle Turkiye Earthquake Dataset" and
  "Turkiye Earthquake 2023". Damaged files are named `1 (n).jpg` and
  undamaged files `2 (n).jpg`.
- `dataset_split/` is made by notebook 2. It copies the same images into
  `train/` (2,189 images) and `val/` (548 images), keeping the class folders.
  The split is 80/20 within each class.

To recount, run this from `Dataset/` in a POSIX shell (Git Bash on Windows):

```bash
for d in Earthquake/* dataset_split/*/*; do echo "$d: $(ls "$d" | wc -l)"; done
```

Other files in this folder:

| File | Purpose |
| --- | --- |
| `earthquake_resnet18_best.pth` | Trained weights, about 45 MB (see below) |
| `hyperparameter_comparison_curves.png` | Chart saved by notebook 5 |
| `hyperparameter_comparison_bar.png` | Chart saved by notebook 5 |
| `test1.png` | The sample image that notebook 4 classifies |

## Notebooks

Start Jupyter from this folder. Every notebook uses paths relative to
`Dataset/`, such as `Earthquake/` and `dataset_split/`. Run them in order.

The notebooks need more packages than the project's `requirements.txt`
provides. With the project's virtual environment active, run:

```bash
pip install pandas matplotlib seaborn scikit-learn tqdm jupyter
jupyter notebook
```

OpenCV, PyTorch, torchvision, and Pillow already come from `requirements.txt`.

### 1. `1_EDA_and_Visualization.ipynb`

Explores the source images. It finds every `.jpg` under `Earthquake/*/` (2,737)
and reads each image's height and width with OpenCV. It then counts images
per class (1,237 damaged, 1,500 undamaged), draws a bar chart of the class
balance, and shows three random photos from each class. It writes no files.

### 2. `2_Train_Test_Split.ipynb`

Builds `dataset_split/`. Despite its name, it makes a train/validation split
only; the project has no separate test set. For each class it splits the
image list 80/20 with scikit-learn's `train_test_split` and
`random_state=42`. It then copies the
files into `dataset_split/train/<class>/` and `dataset_split/val/<class>/`.

| Class | Train | Validation |
| --- | --- | --- |
| Damaged Building | 989 | 248 |
| Undamaged Building | 1,200 | 300 |

The notebook splits the unsorted `glob` listing, so `random_state=42`
reproduces the split only when the file system lists the files in the same
order. The notebook never deletes files. If you re-run it on another machine
or after changing `Earthquake/`, delete `dataset_split/` first. Otherwise old
copies stay behind, and an image can end up in both `train/` and `val/`.

### 3. `3_Model_Training.ipynb`

Trains the classifier and saves the weights.

- **Data.** `torchvision.datasets.ImageFolder` reads `dataset_split/train` and
  `dataset_split/val`. It sorts the class folders alphabetically, so index 0
  is "Damaged Building" and index 1 is "Undamaged Building".
- **Preprocessing.** Every image is resized to 224 x 224 and normalised with
  the ImageNet mean and standard deviation. Training images also get a random
  horizontal flip and a random rotation of up to 10 degrees.
- **Model.** ResNet-18 with ImageNet weights. Every pretrained layer is
  frozen (`requires_grad = False`), and the final layer is replaced with a new
  two-output `fc` layer. Only that layer is optimised. Because the notebook
  calls `model.train()`, the frozen BatchNorm layers still update their
  running mean and variance, and the saved weights include those values.
- **Training.** 10 epochs, batch size 32, cross-entropy loss, and Adam at
  learning rate 0.001. A `ReduceLROnPlateau` scheduler (patience 1, factor
  0.1) watches validation loss. After each epoch the notebook keeps a copy of
  the weights if validation accuracy improved, and restores the best copy at
  the end.
- **Result.** The saved log reports 2 min 51 s on CUDA and a best validation
  accuracy of 98.18%, first reached at epoch 7.
- **Output.** The notebook saves the best weights to
  `earthquake_resnet18_best.pth`, replacing any existing file. It then plots
  the training curves and prints a classification report on the 548
  validation images:

| Class | Precision | Recall | F1 | Images |
| --- | --- | --- | --- | --- |
| Damaged Building | 0.98 | 0.97 | 0.98 | 248 |
| Undamaged Building | 0.98 | 0.99 | 0.98 | 300 |

The notebook also displays a confusion matrix and a ROC curve inline and does
not save them.

The saved output is probably not one 10-epoch run from scratch. The training
cell has execution count 6, while the plotting cell after it has count 4, so
the training cell was run again after the plot. The model, optimiser, and
scheduler are created in the cell before it, so a second run keeps training
the already-trained layer. Its epoch 1 (validation accuracy 97.63%) also starts
far above a fresh layer's first epoch in notebook 5 (96.35%). The plotted
training curves therefore come from an earlier run than the printed log. To
get clean figures, restart the kernel, run notebook 3 top to bottom, and
update `VALIDATION_METRICS` in `../app.py`.

### 4. `4_Test_Saved_Model.ipynb`

Checks the saved weights. It rebuilds a ResNet-18 with a two-output `fc`
layer and loads `earthquake_resnet18_best.pth`. It then classifies
`test1.png` with the validation preprocessing and shows the image with the
predicted class and confidence. To test a random validation image instead,
uncomment the three lines that pick one from
`dataset_split/val/Damaged Building/`.

### 5. `5_Hyperparameter_Tuning.ipynb`

Trains three models with the same frozen-backbone setup and 10 epochs each,
changing only the learning rate and the batch size. Rows are sorted by best
validation accuracy, as the notebook prints them:

| Experiment | Learning rate | Batch size | Best validation accuracy |
| --- | --- | --- | --- |
| Exp 1, baseline | 0.001 | 32 | 97.99% |
| Exp 3, larger batch | 0.001 | 64 | 97.81% |
| Exp 2, lower learning rate | 0.0001 | 32 | 97.08% |

It saves two charts to this folder:

- `hyperparameter_comparison_curves.png`: validation accuracy and validation
  loss for each epoch, one line per experiment.
- `hyperparameter_comparison_bar.png`: the best validation accuracy of each
  experiment.

This notebook does not save any weights.

Exp 1 uses the same settings as notebook 3, yet it reached 97.99%, not
98.18%. Training is not seeded, so batch order and augmentation change from
run to run, and notebook 3's saved figure probably comes from a continued run
(see above).

## The Weights File

`earthquake_resnet18_best.pth` holds the `state_dict` (PyTorch's saved
mapping of layer names to weights) saved by notebook 3. `load_model` in `../app.py` loads it like this:

1. It reads the path from `QUAKESIGHT_MODEL_PATH`, or uses
   `Dataset/earthquake_resnet18_best.pth` next to `app.py`.
2. If the file is missing, it raises `FileNotFoundError`, with a message that
   points to notebook 3. It does this when the module is imported, so neither
   the server nor the tests can start without the file.
3. Otherwise it builds `torchvision.models.resnet18(weights=None)` and swaps in
   `nn.Linear(512, 2)` as `fc`. It then loads the file with
   `torch.load(..., weights_only=True)` and switches the model to evaluation
   mode, on CUDA if available and on CPU otherwise.

## Interface

- **Used by `../app.py`.** `earthquake_resnet18_best.pth`.
- **Used by the notebooks.** `Earthquake/<class>/*.jpg`,
  `dataset_split/{train,val}/<class>/*.jpg`, and `test1.png`.
- **Made by the notebooks.** `dataset_split/` (notebook 2),
  `earthquake_resnet18_best.pth` (notebook 3), and the two
  `hyperparameter_comparison_*.png` charts (notebook 5).

## Invariants

- The class folders must be named exactly `Damaged Building` and
  `Undamaged Building`. Their alphabetical order sets the output indices, and
  `CLASS_NAMES` in `../app.py` depends on that order.
- The weights must come from a ResNet-18 whose `fc` layer has two outputs.
  Any other architecture fails `load_state_dict` in `app.py`.
- `app.py` must preprocess images the same way as the validation transform in
  notebooks 3 to 5: resize to 224 x 224, then ImageNet normalisation. `app.py`
  also applies EXIF orientation, which `ImageFolder`'s loader did not do in
  training.
- `VALIDATION_METRICS` in `../app.py` (98.18% on 548 images) is a copy of the
  notebook 3 result. Update it by hand whenever you retrain.

## Side Effects

- Notebook 2 creates folders and copies files into `dataset_split/`.
- Notebook 3 overwrites `earthquake_resnet18_best.pth`. Notebooks 3 and 5
  download the ImageNet ResNet-18 weights through torchvision the first time
  they run.
- Notebook 5 overwrites the two comparison PNGs.
- Notebooks 1 and 4 only read files.

## Verification

From the project root:

```bash
python -m pytest -q
```

The tests import `app.py`, which loads `Dataset/earthquake_resnet18_best.pth`.
The import fails if the file is missing or does not fit a ResNet-18 with a
two-output `fc` layer, so the tests fail too. No test re-measures accuracy.
