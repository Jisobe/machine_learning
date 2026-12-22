# Machine Learning: Regression, Neural Networks and Clustering

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Status: completed coursework](https://img.shields.io/badge/status-completed%20coursework-lightgrey)

> [!NOTE]
> **Completed coursework, Fall 2026.** These are my assignments for Machine Learning at [Wichita State University](https://www.wichita.edu/). The repo is no longer maintained.

Two end-to-end machine learning projects. Each one goes from raw data to a model and an honest look at its limits:

| Assignment | Data | What I did |
| --- | --- | --- |
| [Assignment 2](insurance-regression-classification/insurance_regression_classification.ipynb) | 1,338 medical insurance records | Four regression and classification experiments comparing baselines, linear models and decision trees, including a lesson in data leakage |
| [Assignment 3](neural-networks-and-clustering/neural_networks_and_clustering.ipynb) | 6,000 bank marketing records and 400 face images | Repaired messy data, trained neural networks in PyTorch, then grouped faces with K-means, Gaussian mixtures and DBSCAN |

## Assignment 3: Neural networks and clustering

### Cleaning the data

The bank data came with planted problems. I removed 60 duplicate records and normalized inconsistent text like `"  SERVICES  "`. I also turned unreadable or impossible values (blank ages, ages outside 18–100, and balances recorded as `not_recorded`) into missing values, then filled them using medians from the training set only. Negative balances are real overdrafts, so all 478 were kept.

### Predicting which customers subscribe

Only about 12% of customers subscribed, so a model that always predicts "no" is 88% accurate and useless. I judged models on F1 score instead, which only rewards finding the subscribers.

I trained three PyTorch networks (32 units, 128 units, and 128 units with dropout) on a 60/20/20 train, validation and test split:

![Training and validation loss curves for three networks](screenshots/a3-learning-curves.png)

- **Bigger networks overfit sooner.** The 128-unit network's validation loss bottoms out at epoch 4 and then climbs, while its training loss keeps falling. Dropout narrows that gap.
- **The validation set chose the model** (the 128-unit network, F1 0.33), and I evaluated it on the test set only once: F1 0.32, with precision 0.55 and recall 0.23.
- **This is a hard problem.** Even the best model catches fewer than a quarter of subscribers, but that's a real improvement over a baseline that catches none.

### Grouping faces without labels

I clustered 400 face images with K-means (k = 10, 20 and 40), a Gaussian mixture model and DBSCAN. Then I checked the groups against the real identities, which the assignment kept hidden until the end.

![DBSCAN coverage and silhouette at two eps values](screenshots/a3-dbscan-tradeoff.png)

- **DBSCAN trades coverage for tidiness.** With eps = 6 it keeps only 27% of the faces, in tight groups. With eps = 9 it keeps 97%, but the groups blur together.
- **The groups only partly match people.** The adjusted Rand index against true identities was 0.30 for K-means and 0.25 for the Gaussian mixture. The clusters often grouped faces by brightness, pose or glasses as well as by person.

## Assignment 2: Insurance charges and BMI

I ran four experiments on the same insurance data. Each one compared a simple baseline, a linear model, a decision tree limited to depth 4, and an unrestricted tree:

| Experiment | Target | Best model | Result |
| --- | --- | --- | --- |
| 1 | Charges (regression) | Depth-4 tree | R² 0.86, against 0.75 for linear regression |
| 2 | High charges, $10,000 or more (classification) | Logistic regression and depth-4 tree tie | 91% accuracy, against 53% for the baseline |
| 3 | BMI (regression) | Linear regression | R² 0.09, barely better than guessing |
| 4 | BMI 30 or above (classification) | Depth-4 tree by accuracy, logistic regression by F1 | 59% accuracy, against 53% for the baseline |

**What I took away from it:**
- **Unrestricted trees overfit.** In Experiment 1, the unrestricted tree's training error was about a twelfth of its test error.
- **Some targets just aren't predictable from the data.** Smoking status drives charges, but nothing in the data says much about BMI.
- **A feature that improves the numbers can still be wrong to use.** Adding charges as a predictor raised BMI accuracy from 58% to 66%. But charges only exist after a medical visit, so a model meant to predict BMI before the visit couldn't use them. Including them would be data leakage.

## Run it

Assignment 3 was run with Python 3.12.

```bash
cd insurance-regression-classification   # or neural-networks-and-clustering
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook
```

**Data:** Assignment 2's `insurance.csv` is included. Assignment 3 used course-supplied data that isn't included here, so its notebook won't run as is:
- **Bank marketing:** a deliberately modified teaching copy of the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Rita and Cortez, 2014, CC BY 4.0). The original won't reproduce the cleaning steps or results exactly.
- **Faces:** the [Olivetti faces dataset](https://scikit-learn.org/stable/datasets/real_world.html#the-olivetti-faces-dataset) from AT&T Laboratories Cambridge, available through scikit-learn's `fetch_olivetti_faces`.

**Credit:** the instructor provided the assignment prompts, the Assignment 2 notebook outline and the datasets. The code, analysis and written answers are my own.
