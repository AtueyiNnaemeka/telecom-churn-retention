# Data

This project uses the **Cell2Cell telecom churn dataset**, published on Kaggle:
https://www.kaggle.com/datasets/jpacse/datasets-for-churn-telecom

The files are **not included** in this repository because the Kaggle page gives no licence. The notebook downloads them itself with `kagglehub` (no API key needed for public datasets) and checks them against these MD5 checksums:

| File | Rows | Use | MD5 |
|---|---|---|---|
| `cell2celltrain.csv` | 51,047 | Training and testing (has churn labels) | `4e746027551a40b649677606bd4e80a3` |
| `cell2cellholdout.csv` | 20,000 | Drift check and scoring demo only (no labels) | `4a1ef2f2f325246e6ff605fae244a56a` |

To use your own copy, put both files in this folder. Git ignores CSV files here.

**About the data:** 58 columns covering usage, billing, customer care, handsets, demographics and marketing. The sample was built with extra leavers (28.8% churn against roughly 2 to 4% in the source company), as described by Umayaparvathi and Iyakutti (2016). Notebook section 6 explains how this affects the results.
