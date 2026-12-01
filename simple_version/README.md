# Clustering human activities (UCI HAR): simple version

MAI601 Data Mining project. This is a **beginner-friendly rewrite** of the group notebook (`har-clustering-from-scratch`).
It gives **the same results**: all 38 result files were compared number by number with the original run.

## What is different from the original

* **Explained:** every section starts with a plain-English explanation of what it does and why.
* **Simpler Python:** one step per line, a comment on every step, clear names, no `lambda`,
  plain `for` loops instead of NumPy tricks, and functions return dictionaries (`result["labels"]`).
* **Descriptive names:** every variable has a real name (for example `chosen_pca_size`, `true_labels`, `time_median`), and the improved methods are called **2L-SCK** (Two-Level Subject-Centred K-means) and **3L-SCK** (Three-Level Subject-Centred K-means).
* **Same algorithms, same settings, same seeds**, so the numbers are identical (only run times change).
* `results/cluster_labels.csv` now also includes the HDBSCAN labels, which the original saved too early to include.

## How to run

1. `pip install -r requirements.txt`
2. Open `HAR_Clustering_SIMPLE.ipynb` and choose **Run All** (about 15 minutes on a laptop).
   The notebook uses `uci_har.zip` from the main folder of this repository (one folder up), so nothing needs to be copied.
   It also accepts the zip (under any name) placed next to the notebook. On Google Colab, upload it when asked.

The notebook is saved with the outputs of a full run, so you can read every table without running it.

## Main results (all 10,299 windows)

| Method | Features | Accuracy | F-measure | NMI | ARI |
|---|---|---|---|---|---|
| K-means | raw-561 | 0.599 | 0.583 | 0.589 | 0.461 |
| K-means | PCA-20 | 0.599 | 0.583 | 0.588 | 0.461 |
| DBSCAN (knee eps) | raw-561 | 0.184 | 0.053 | 0.047 | 0.002 |
| DBSCAN (knee eps) | PCA-20 | 0.353 | 0.179 | 0.536 | 0.330 |
| GMM (full, EM) | raw-561 | 0.589 | 0.557 | 0.599 | 0.481 |
| GMM (full, EM) | PCA-20 | 0.623 | 0.618 | 0.620 | 0.492 |
| **3L-SCK** (settings chosen without labels: p=8, w=0) | raw-561 | **0.891** | **0.895** | **0.835** | **0.789** |
| 3L-SCK, label-tuned upper bound (p=15, w=2) | raw-561 | 0.965 | 0.966 | 0.913 | 0.918 |

The upper-bound row picked p and w by looking at the accuracy, so it is not a fair unsupervised result.

## Dataset

Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013), *Human Activity Recognition Using Smartphones*, UCI Machine Learning Repository,
https://doi.org/10.24432/C54S4K (CC BY 4.0). `uci_har.zip` is the unchanged original archive.
