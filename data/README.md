# Data

The dataset images are not stored in this repository. You only need them to
re-run the notebooks. The API and the tests use the trained weights in
`../models/` and do not read anything from here.

## Getting the images

The model was trained on overhead photos of building roofs taken after the
2023 earthquake in Turkiye. Notebook 1's chart titles call the source the
"Kaggle Turkiye Earthquake Dataset". Download it from Kaggle and place the two
class folders here, named exactly as below:

```text
data/
`-- Earthquake/
    |-- Damaged Building/      1,237 images, named 1 (n).jpg
    `-- Undamaged Building/    1,500 images, named 2 (n).jpg
```

The folder names matter. `torchvision.datasets.ImageFolder` numbers the
classes in alphabetical order, and `CLASS_NAMES` in `../app.py` expects index
0 to be "Damaged Building".

## Building the train/validation split

Run `../notebooks/2_Train_Test_Split.ipynb`. It copies the images into
`data/dataset_split/`, 80/20 within each class:

| Folder | Images |
| --- | --- |
| `dataset_split/train/Damaged Building/` | 989 |
| `dataset_split/train/Undamaged Building/` | 1,200 |
| `dataset_split/val/Damaged Building/` | 248 |
| `dataset_split/val/Undamaged Building/` | 300 |

The notebook never deletes files. Delete `dataset_split/` before re-running it,
or old copies stay behind and an image can end up in both `train/` and `val/`.

To check the counts, run this from `data/` in a POSIX shell (Git Bash on
Windows):

```bash
for d in Earthquake/* dataset_split/*/*; do echo "$d: $(ls "$d" | wc -l)"; done
```

Everything in this folder except this README is ignored by Git.
