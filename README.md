# Clustering Human Activities from Smartphone Sensor Data

**MAI601 Data Mining: course project.** We cluster the UCI Human Activity Recognition (HAR) data with **K-means**, **DBSCAN** and a **Gaussian mixture model fitted with EM**, plus **HDBSCAN** as an extension. All of them, and PCA, the Hungarian algorithm and every evaluation measure, are written **from scratch in NumPy**. No scikit-learn or SciPy clustering code is used. pandas and matplotlib only load data, show tables and draw plots.

Everything is in **one notebook**, [`HAR_Clustering_FINAL.ipynb`](HAR_Clustering_FINAL.ipynb). It is saved with the outputs of one complete run, so every table and figure can be read on GitHub without running anything.

---

## Contents of this repository

| Path | What it is |
|---|---|
| `HAR_Clustering_FINAL.ipynb` | The full project: code, explanations and saved outputs (22 sections) |
| `uci_har.zip` | The UCI HAR dataset (original archive, included so the notebook runs offline) |
| `results/` | Every table as CSV, the report tables as LaTeX (`table_size_*.tex`) and the data-size figure |
| `requirements.txt` | Exact package versions the run was made with |
| `simple_version/` | A beginner-friendly rewrite of the same notebook with plain-English explanations and simpler code. It gives the same results and runs in about 15 minutes; see its own [README](simple_version/README.md) |

## How to run it

1. Install Python 3.12 (3.10 or newer should also work) and the packages:
   ```
   pip install -r requirements.txt
   ```
2. Open `HAR_Clustering_FINAL.ipynb` in Jupyter or VS Code and choose **Run All**, or run it from a terminal:
   ```
   jupyter nbconvert --to notebook --execute --inplace HAR_Clustering_FINAL.ipynb
   ```
3. Section 2 finds `uci_har.zip` next to the notebook and extracts it to `har_data/` on the first run. **Google Colab:** upload `uci_har.zip` when the cell asks for it.

A full run takes **about 2 hours on a laptop CPU**. Most of that time goes to GMM on all 561 features and to the data-size sweeps. Every setting (seeds, K, restarts, sweep sizes, ε rule) is in **Section 1**. To get a quicker run, lower `SAMPLE_REPEATS`, `BOOT_B` and `STAB_SEEDS` there. Every random step uses a fixed seed (`RANDOM_SEED = 42`), so a rerun reproduces the saved numbers up to the timings.

## What was done, and why

**Data.** UCI HAR has 10,299 windows of 2.56 s with 561 features each, from 30 subjects and six activities (walking, upstairs, downstairs, sitting, standing, lying). Train and test are pooled because clustering is unsupervised. The labels are used **only for evaluation**.

**Two representations.** Every method is run on **raw-561** (all 561 features as provided; they are already scaled to [-1, 1] by the dataset authors, so no further standardisation is applied) and on **PCA-20** (the first 20 principal components, fitted once and shared by all methods). The two are reported separately, so that a gain from PCA is not credited to an algorithm.

**Algorithms (from scratch).**
* **K-means** with k-means++ initialisation and 10 restarts, keeping the lowest WCSS.
* **DBSCAN** with ε chosen label-free from the knee of the k-distance curve (the point farthest from the chord). MinPts and ε are swept in Section 8.
* **GMM with EM** with full, diagonal and spherical covariance, log-sum-exp E-step, λI regularisation and K-means initialisation. BIC is used for model choice (Section 11).
* **HDBSCAN**, an extension that needs no global ε: core distances, mutual reachability, a Prim minimum spanning tree, a condensed tree and excess-of-mass selection (Section 22).

**Evaluation.** Purity; accuracy, precision, recall and F-measure after Hungarian matching of clusters to classes; pairwise F; NMI; ARI; silhouette; Dunn; and running time. DBSCAN's noise points count as errors for accuracy and purity, as singletons for NMI, ARI and pairwise F, and are left out of silhouette and Dunn.

**Improved pipeline: SH3K.** The main source of error is that windows group by **person** as much as by activity. SH3K therefore:
1. smooths each subject's windows over time (window w);
2. removes each subject's mean (subject centring);
3. clusters in three levels: static or dynamic first, then within each group, using p principal components.

p and w are chosen **without labels**, by stability (mean pairwise ARI over 5 seeds). Ties are broken by silhouette. A label-tuned setting is also reported, clearly marked as an *upper bound* only.

**Further analyses.** Effect of data size (samples, PCA components and original features), with purity, accuracy, P, R, F and time in each table (Sections 15 and 17); bootstrap 95% intervals and exact Wilcoxon signed-rank tests (Section 18); measured time complexity as log–log slopes (Section 19); per-subject accuracy (Section 20); and generalisation to unseen subjects (Section 21).

## Key results

| Method | Features | Accuracy | F-measure | NMI | ARI |
|---|---|---|---|---|---|
| K-means | raw-561 | 0.599 | 0.583 | 0.589 | 0.461 |
| K-means | PCA-20 | 0.599 | 0.583 | 0.588 | 0.461 |
| DBSCAN (knee ε) | raw-561 | 0.184 | 0.053 | 0.047 | 0.002 |
| DBSCAN (knee ε) | PCA-20 | 0.353 | 0.179 | 0.536 | 0.330 |
| GMM (full, EM) | raw-561 | 0.589 | 0.557 | 0.599 | 0.481 |
| GMM (full, EM) | PCA-20 | 0.623 | 0.618 | 0.620 | 0.492 |
| **SH3K-K-means** (label-free, p=8, w=0) | raw-561 | **0.891** | **0.896** | **0.835** | **0.789** |
| SH3K-K-means, label-tuned upper bound (p=15, w=2) | raw-561 | 0.965 | 0.966 | 0.913 | 0.918 |

* **Subject effect.** Centring each subject alone lifts K-means from 0.599 to 0.729. Full SH3K reaches 0.891, and **all 30 subjects** improve (worst subject 0.399 → 0.776).
* **Unseen subjects.** SH3K fitted on the 21 training subjects scores **0.887** on the 9 held-out test subjects, the same as when fitted on all 30 (0.887). K-means scores 0.593 in the same setting.
* **Significance.** GMM beats K-means on PCA-20 for the fixed seed (+0.026, 95% CI [0.017, 0.037]), but over 10 seeds the difference is **not significant** (exact Wilcoxon p = 0.82). SH3K against K-means: +0.292, CI [0.282, 0.304], p = 0.002.
* **Density methods.** With a label-free ε, DBSCAN merges everything into one cluster on raw-561. On PCA-20 it mainly separates static from dynamic activities: 0.796 accuracy on the three-group task (dynamic, sitting/standing, lying), the best of all methods there. HDBSCAN gives the same split without a global ε (0.783).
* **Measured complexity.** The log–log slope of time against n is 1.55 for K-means, 1.55 for DBSCAN and 1.21 for GMM. Each time is the median of 3 timed runs.

All numbers come from `results/main_results.csv`, `improved_results.csv`, `per_subject_summary.csv`, `generalisation_unseen_subjects.csv`, `bootstrap_differences.csv`, `wilcoxon_tests.csv`, `three_groups.csv`, `hdbscan_results.csv` and `complexity_slopes.csv`.

## Results files (`results/`)

| File | Section | Content |
|---|---|---|
| `preprocessing_time.csv` | 3 | Time for scaling and PCA |
| `kmeans_elbow.csv`, `kmeans_wcss_log.csv` | 5, 10 | Elbow curve; WCSS per iteration |
| `k_distances.csv`, `dbscan_minpts.csv`, `dbscan_eps_sweep.csv` | 8 | k-distance curve, MinPts and ε sweeps |
| `main_results.csv` | 9 | Main comparison, all measures, raw-561 and PCA-20 |
| `seeds_mean_std.csv`, `per_seed_scores.csv` | 10, 18 | Mean ± std over 10 seeds; per-seed scores |
| `gmm_loglik_log.csv`, `gmm_covariance.csv`, `gmm_bic.csv` | 10, 11 | EM convergence, covariance types, BIC against K |
| `sh3k_selection_*.csv`, `sh3k_sensitivity.csv`, `improved_results.csv` | 12 | Label-free choice of p and w; SH2K and SH3K results |
| `contingency_*.csv`, `cluster_labels.csv` | 13, 16 | Cluster × class tables; cluster label of every window |
| `three_groups.csv` | 14 | Three-group task |
| `sample_sweep*.csv`, `feature_sweep_*.csv` | 15 | Effect of the number of samples and features |
| `table_size_*.csv` / `.tex`, `data_size_all_metrics.png` | 17 | Data-size tables (purity, accuracy, P, R, F, time) for the report |
| `bootstrap_ci.csv`, `bootstrap_differences.csv`, `wilcoxon_tests.csv` | 18 | Statistical tests |
| `complexity_slopes.csv` | 19 | Measured against theoretical complexity |
| `per_subject_accuracy.csv`, `per_subject_summary.csv` | 20 | Accuracy for each of the 30 subjects |
| `generalisation_unseen_subjects.csv` | 21 | SH3K on subjects not seen during fitting |
| `hdbscan_results.csv`, `contingency_HDBSCAN.csv` | 22 | HDBSCAN |

## Dataset and licence

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L. and Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archive in this repository is the unchanged original.
