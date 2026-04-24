# CheXpert Dataset

This project uses the **Stanford CheXpert** dataset, which is too large (~439 GB full / ~11 GB small) to include in the repository.

## Download Instructions

1. Visit the [Stanford CheXpert page](https://stanfordmlgroup.github.io/competitions/chexpert/)
2. Register and request access to the dataset
3. Download the **CheXpert-v1.0-small** dataset (recommended for reproduction)
4. Extract to `data/chexpert/` so the structure looks like:

```
data/
└── chexpert/
    ├── train/
    │   └── patient*/
    │       └── study*/
    │           └── *.jpg
    ├── valid/
    │   └── patient*/
    │       └── study*/
    │           └── *.jpg
    ├── train.csv
    └── valid.csv
```

## Alternative: Kaggle

The dataset is also available on Kaggle:
- [CheXpert on Kaggle](https://www.kaggle.com/datasets/ashery/chexpert)

## Label Encoding

| Value | Meaning     |
|-------|-------------|
| 0.0   | Negative    |
| 1.0   | Positive    |
| -1.0  | Uncertain   |
| NaN   | Unmentioned |

Our model uses the **U-Ignore** approach: uncertain labels (-1.0) are excluded from loss computation during training.
