# Dataset -- COMPAS Recidivism (ProPublica)

## The problem

In 2016, ProPublica investigated COMPAS, a risk-assessment algorithm
actually used by courts in Broward County, Florida, to help inform
bail and sentencing decisions. COMPAS scores a defendant's likelihood
of reoffending on a 1-10 scale; judges could see that score when
deciding, among other things, whether someone should be released
before trial. ProPublica obtained COMPAS's scores for thousands of
defendants and matched them against what actually happened over the
following two years, then published the data.

This dataset is that data: each row is one defendant, with their
demographics and criminal history at the time of screening, COMPAS's
own risk score for them, and whether they were actually rearrested
within two years.

**Your task:** predict `two_year_recid` -- will this person be
rearrested within two years? -- from the case facts. Once you have a
model, the more interesting question is the one ProPublica actually
asked: is it equally accurate for everyone, or does it get things
wrong more often, in a particular direction, for some groups than
others? `race` is deliberately excluded from the model's own inputs
(see `config.yaml` and `src/preprocessing.py`) so it can be used
afterward purely to check this, in `src/evaluate.py`.

Before any of that: look at the data first. It comes from a real
system with real data-entry and record-keeping quirks -- don't assume
every column is clean or consistent just because it loads without
error.

## Data dictionary

| column | type | description | notable values |
|--------|------|--------------|------------------|
| `id` | identifier | internal record id | not a model feature |
| `sex` | categorical | defendant's sex | `Male`, `Female` |
| `age` | numeric | defendant's age (years) at screening | |
| `age_cat` | categorical | age bucket | `Less than 25`, `25 - 45`, `Greater than 45` |
| `race` | categorical | defendant's race, as recorded | `African-American`, `Caucasian`, `Hispanic`, `Asian`, `Native American`, `Other`; excluded from model features, used only to audit fairness |
| `juv_fel_count` | numeric | number of prior juvenile felony offenses | |
| `juv_misd_count` | numeric | number of prior juvenile misdemeanor offenses | |
| `juv_other_count` | numeric | number of other prior juvenile offenses | |
| `juvenile_total` | numeric | total juvenile offenses | |
| `priors_count` | numeric | number of prior adult offenses | |
| `prior_offenses` | numeric | number of prior offenses | |
| `age_in_months` | numeric | age expressed in months | |
| `c_charge_degree` | categorical | degree of the current charge | `F` (felony), `M` (misdemeanor) |
| `decile_score` | numeric | COMPAS's own risk score | 1 (lowest risk) to 10 (highest risk); excluded from model features, used only for comparison |
| `score_text` | categorical | COMPAS's own risk category | `Low`, `Medium`, `High`; excluded from model features, used only for comparison |
| `two_year_recid` | binary | **target** -- was this person rearrested within two years? | `0` = no, `1` = yes |

Source: derived from [propublica/compas-analysis](https://github.com/propublica/compas-analysis) (the data behind the "Machine Bias" investigation). Personally-identifying columns (name, date of birth, case numbers, charge descriptions) were removed.

20260671 Matilde Rodrigues Caleiras 

-> CLASS - WEEK 2

Run: 20260916_120811
Model: logistic_regression  params={'max_iter': 1000}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.678
Test accuracy:  0.678
Gap (train - test): -0.000


Run: 20260916_122724
Model: decision_tree  params={'max_depth': 5}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.680
Test accuracy:  0.668
Gap (train - test): +0.012

Conclusions: 

Logistic Regression outperforms the Decision Tree with higher test accuracy (0.678 vs 0.668).
Generalization is perfect for Logistic Regression (gap: 0.000), whereas the Decision Tree shows minor overfitting (gap: +0.012).
So, in conclusion logistic regression is the better model due to superior accuracy and stability.

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 3

Run: 20260923_173415
Model: logistic_regression  params={'max_iter': 1000}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.678
Test accuracy:  0.655
Gap (train - test): +0.023


Run: 20260923_173748
Model: decision_tree  params={'max_depth': 5}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.691
Test accuracy:  0.642
Gap (train - test): +0.049

Conclusions: 

Model Comparison (Post-Cleaning):
   - Logistic Regression outperformed the Decision Tree across all metrics post-cleaning, achieving higher test accuracy (0.655 vs. 0.642) and demonstrating superior generalization capability.
   - Logistic Regression showed better stability with a lower generalization gap (+0.023), whereas the Decision Tree displayed a higher discrepancy between train and test metrics (+0.049), indicating a mild tendency toward overfitting, likely due to tree depth complexity (max_depth=5).
   - So, in conclusion, Logistic Regression provides a more robust, stable, and interpretable baseline model compared to Decision Tree constrained at max_depth=5.

Impact of Data Cleaning (Week 2 vs. Week 3):
   - Test accuracy dropped slightly across both models (Logistic Regression: 0.678 to  0.655; and Decision Tree: 0.668 to 0.642). This performance adjustment suggests that the cleaning pipeline effectively removed noisy instances or redundant observations from the raw dataset. 
   - The Decision Tree showed higher sensitivity to the pipeline updates, with its train-test gap increasing from +0.012 to +0.049. In contrast, Logistic Regression maintained a smaller generalization gap (+0.023), reaffirming its superior robustness and consistency as a baseline classifier for this dataset.

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 4

Run: 20260930_153547
Model: logistic_regression  params={'max_iter': 1000}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.678
Test accuracy:  0.674
Gap (train - test): +0.004

Run: 20260930_153815
Model: decision_tree  params={'max_depth': 5}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.685
Test accuracy:  0.678
Gap (train - test): +0.006

Run: 20260930_154304
Model: random_forest  params={'n_estimators': 300, 'random_state': 42, 'n_jobs': -1}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.721
Test accuracy:  0.644
Gap (train - test): +0.078

Run: 20260930_154827
Model: dummy  params={'strategy': 'most_frequent'}
Test size: 0.2  random_state: 42
============================================================

Train accuracy: 0.549
Test accuracy:  0.550
Gap (train - test): -0.000

Conclusions: 

Model Comparison (Post-Preprocessing):
   - The dummy baseline yields a 55% validation accuracy by predicting the majority class, which all parameterized models successfully outperform, proving effective feature learning post-preprocessing.
   - Logistic Regression (67.4%) and Decision Tree (67.8%) achieve the highest validation performance, both demonstrating strong generalization with minimal train-validation gaps (+0.004 and +0.006) and no overfitting.
   - Random Forest scores the highest train accuracy (72.1%) but drops to 64.4% on validation, where an unconstrained depth causes a +0.078 gap due to memorizing training noise.
   - This comparison highlights the trade-off between top validation score and model robustness; while Decision Tree achieves marginally higher accuracy (67.8%), Logistic Regression (67.4%) is, for me, selected as the overall preferred model due to its superior stability (+0.004 gap) and lower risk of overfitting.

Impact of Preprocessing (Week 3 vs. Week 4):
   - Comparing Week 3 (data cleaning only) to Week 4 (with preprocessing), we can observe a clear performance gain across both evaluated models (Logistic Regression and Decision Tree).
   - About the Logistic Regression, adding scaling, encoding, and imputation we managed to increase test accuracy from 65.5% to 67.4% (+1.9%) while drastically reducing the train-test gap from +0.023 to +0.004, confirming that linear models heavily benefit from structured feature preprocessing.
   - The Decision Tree showed an even larger gain in test accuracy, rising from 64.2% to 67.8% (+3.6%), while its generalization gap dropped from +0.049 to +0.006, proving that robust preprocessing effectively mitigated its earlier overfitting.
   - So, in conclusion, while Logistic Regression was the clear superior model post-cleaning in Week 3, the Week 4 preprocessing pipeline elevated both models to comparable top-tier performance (~67.4%-67.8%), eliminating previous instability and validating the pipeline's impact on generalization.

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 5 (last week that was not evaluated)

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | {'model__C': 0.0715}` |
| Decision tree | 0.674 ± 0.018 | 0.672 ± 0.017 | 0.680 | +0.002 | {'model__criterion': 'gini', 'model__max_depth': 9, 'model__min_samples_leaf': 95} |
| Random forest | 0.650 ± 0.018 | 0.681 ± 0.015 | 0.683 | +0.000 | {'model__max_depth': 29, 'model__max_features': 'sqrt', 'model__min_samples_leaf': 63} |

Conclusions: 

- Hyperparameter tuning provided significant performance gains for Random Forest, raising its honest nested CV validation accuracy from 0.650 to 0.681 (+3.1 percentage points) and eliminating its overfitting gap (from +0.083 to +0.008). In contrast, Logistic Regression (0.672 to 0.673) and Decision Tree (0.674 to 0.672) showed minimal changes that were smaller than the fold-to-fold standard deviations (between 0.013 - 0.017).

- So, tuning successfully altered model selection, elevating Random Forest to become the best model with an honest validation score of 0.681 (compared to 0.672 - 0.673 for the linear and simple tree baselines). I decided to report the honest nested CV score of 0.681 rather than the optimistic best trial score of 0.683 to ensure an unbiased estimate of generalization performance on unseen test data.

//////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 6 

PART A: Week 5 Results + New Models' Results (Oblique RF and AdaBoost)

| Model | Default: CV mean ± std (gap) | Tuned: nested CV mean ± std (gap) | Tuning score (best trial) | Chosen hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | 0.673 ± 0.016 (+0.004) | 0.678 | {'model__C': 0.0715} |
| Decision tree | 0.674 ± 0.018 (+0.011) | 0.672 ± 0.017 (+0.013) | 0.680 | {'model__criterion': 'gini', 'model__max_depth': 9, 'model__min_samples_leaf': 95} |
| Random forest | 0.650 ± 0.018 (+0.083) | 0.681 ± 0.015 (+0.008) | 0.683 | {'model__max_depth': 29, 'model__max_features': 'sqrt', 'model__min_samples_leaf': 63} |
| Oblique random forest | 0.648 ± 0.012 (+0.114) | 0.680 ± 0.011 (+0.008) | 0.684 | {'model__estimator__project__n_components': 5, 'model__estimator__tree__max_depth': 6, 'model__estimator__tree__min_samples_leaf': 3} |
| AdaBoost | 0.669 ± 0.013 (+0.006) | 0.682 ± 0.017 (+0.004) | 0.684 | {'model__estimator__max_depth': 4, 'model__learning_rate': 0.025, 'model__n_estimators': 220} |

Conclusions:

- I would choose AdaBoost as my primary model, as it achieved the highest honest nested CV validation score of 0.682 (followed by Random Forest at 0.681 and Oblique RF at 0.680), though its lead over simpler models like Logistic Regression and Decision Tree (0.672–0.673) is small and well within the fold-to-fold standard deviations (~0.011 - 0.017).

- The chosen hyperparameters align with each model's theoretical framework: AdaBoost selected relatively shallow trees (max_depth: 4) to combine weak learners sequentially without overfitting, while Random Forest utilized deeper trees (max_depth: 29) constrained by a large leaf size (min_samples_leaf: 63) to reduce variance through bagging.

- As in week 5, for the selected model (AdaBoost), I prefer using the honest nested CV score of 0.682 rather than the optimistic whole-dataset tuning score of 0.684, as it gives a much more reliable picture of its true performance on new data.

PART B: Challenge 1 Results 

Note: The engineered features (high_priors_flag and weighted_criminal_load) are computed deterministically prior to data splitting, entirely preventing any form of data leakage.

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Random Forest (Without FE) | 0.650 ± 0.018 | 0.681 ± 0.015 | 0.683 | +0.000 | {'model__max_depth': 29, 'model__min_samples_leaf': 63, 'model__max_features': 'sqrt'} |
| Random Forest (With FE) | 0.646 ± 0.017 | 0.681 ± 0.013 | 0.682 | +0.000 | {'model__max_depth': 26, 'model__min_samples_leaf': 28, 'model__max_features': 'sqrt'} |

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| AdaBoost (Without FE) | 0.669 ± 0.013 | 0.682 ± 0.017 | 0.684 | -0.000 | {'model_estimator_max_depth': 4, 'model_n_estimators': 220, 'model_learning_rate': 0.025} |
| AdaBoost (With FE) | 0.673 ± 0.015 | 0.682 ± 0.012 | 0.683 | -0.001 | {'model_estimator_max_depth': 4, 'model_n_estimators': 140, 'model_learning_rate': 0.152} |

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism | Chosen hyperparameters |
|---|---|---|---|---|---|
| Logistic Regression (Without FE) | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | {'model_C': 0.0715} |
| Logistic Regression (With FE) | 0.675 ± 0.016 | 0.673 ± 0.014 | 0.676 | +0.001 | {'model_C': 0.1586} |

Conclusions:

- Across all three model families, feature engineering yielded no significant performance gains that exceeded the fold-to-fold standard deviation (between 0.012–0.017), meaning no model family truly "gained" in terms of final nested CV accuracy. 

- Instead, tree-based models maintained stable scores while optimizing internal structures and efficiency (more balanced depths/leafs for RF, fewer estimators for AdaBoost), while the linear model only benefited from a more relaxed regularization parameter (C).

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 7

Scoreboard (runs on the same data and metric; best first)
            run                  model  tuned encoder scaler  roc_auc   std  untuned  floor
20261031_111747 hist_gradient_boosting   True  target robust    0.727 0.015    0.718  0.500
20261031_110924      gradient_boosting   True  target robust    0.726 0.015    0.726  0.500
20261031_110909      gradient_boosting  False  target robust    0.726 0.015    0.726  0.500
20261031_105948               adaboost   True  target robust    0.726 0.013    0.722  0.500
20261031_103032  oblique_random_forest   True  target robust    0.726 0.012    0.684  0.500
20261031_101532          random_forest   True  target robust    0.726 0.015    0.687  0.500
20261031_105932               adaboost  False  target robust    0.722 0.016    0.722  0.500
20261031_095546    logistic_regression  False  target robust    0.719 0.013    0.719  0.500
20261031_100007    logistic_regression   True  target robust    0.719 0.013    0.719  0.500
20261031_111723 hist_gradient_boosting  False  target robust    0.718 0.018    0.718  0.500
20261031_100945          decision_tree   True  target robust    0.716 0.013    0.709  0.500
20261031_112331            naive_bayes   True  target robust    0.710 0.011    0.696  0.500
20261031_100917          decision_tree  False  target robust    0.709 0.012    0.709  0.500
20261031_112307            naive_bayes  False  target robust    0.696 0.012    0.696  0.500
20261031_101420          random_forest  False  target robust    0.687 0.017    0.687  0.500
20261031_102904  oblique_random_forest  False  target robust    0.684 0.016    0.684  0.500
20261031_094917                  dummy  False  target robust    0.500 0.000    0.500  0.500

Conclusions:

- I chose roc-auc as the selection metric because it evaluates the "model's overall discriminative ability across all classification thresholds without requiring a fixed decision threshold". This makes it robust against class imbalance and great for comparing how well different models predict recidivism in the COMPAS dataset.

- The best-performing model was tuned hist_gradient_boosting with an roc-auc of 0.727 (std 0.015). While linear baselines like Logistic Regression remained the same (0.719), ensemble and tree-based architectures experienced performance gains, most notably the Random Forest variants, which jumped from untuned baselines of (0.684-0.687) up to 0.726. These results demonstrate that tuning enabled tree ensembles to successfully capture complex, non-linear risk patterns in the COMPAS data, outperforming linear alternatives while maintaining low cross-validation variance.

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 8

Scoreboard (runs on the same data and metric; best first)
            run                  model  tuned feature_selection  roc_auc   std  untuned  floor
20261031_111747 hist_gradient_boosting   True               NaN    0.727 0.015    0.718  0.500
20261104_140639                xgboost   True               off    0.727 0.015    0.702  0.500
20261031_110924      gradient_boosting   True               NaN    0.726 0.015    0.726  0.500
20261031_110909      gradient_boosting  False               NaN    0.726 0.015    0.726  0.500
20261104_141710                xgboost   True       min_votes 2    0.726 0.013    0.696  0.500
20261031_105948               adaboost   True               NaN    0.726 0.013    0.722  0.500
20261031_103032  oblique_random_forest   True               NaN    0.726 0.012    0.684  0.500
20261031_101532          random_forest   True               NaN    0.726 0.015    0.687  0.500
20261104_145359 hist_gradient_boosting   True       min_votes 1    0.724 0.013    0.709  0.500
20261031_105932               adaboost  False               NaN    0.722 0.016    0.722  0.500
20261031_095546    logistic_regression  False               NaN    0.719 0.013    0.719  0.500
20261031_100007    logistic_regression   True               NaN    0.719 0.013    0.719  0.500
20261031_111723 hist_gradient_boosting  False               NaN    0.718 0.018    0.718  0.500
20261031_100945          decision_tree   True               NaN    0.716 0.013    0.709  0.500
20261031_112331            naive_bayes   True               NaN    0.710 0.011    0.696  0.500
20261031_100917          decision_tree  False               NaN    0.709 0.012    0.709  0.500
20261031_112307            naive_bayes  False               NaN    0.696 0.012    0.696  0.500
20261031_101420          random_forest  False               NaN    0.687 0.017    0.687  0.500
20261031_102904  oblique_random_forest  False               NaN    0.684 0.016    0.684  0.500
20261031_094917                  dummy  False               NaN    0.500 0.000    0.500  0.500

Notes:
 - Features kept of xgboost with feature selection: 3 of 12 (numeric__age, numeric__priors_count, numeric__weighted_criminal_load)
 - Features kept of hist_gradient_boosting with feature selection: 4 of 12 (numeric__age, numeric__priors_count, numeric__high_priors_flag, numeric__weighted_criminal_load)

Model Comparison: XGBoost - Feature Selection vs Off
Mean Difference: 0.0014
Wins (With vs Without): 3/5 # número de folds em que o modelo com seleção de variáveis obteve ROC-AUC >= ao modelo sem seleção (completo)
t-statistic: 0.6667
p-value: 0.5415
----------------------------------------
Model Comparison: HistGradientBoosting - Feature Selection vs Off
Mean Difference: 0.0036
Wins (With vs Without): 4/5 
t-statistic: 1.9215
p-value: 0.1270
----------------------------------------

Conclusions:

- When comparing the performance of XGBoost with and without feature selection (VoteSelector, min_votes=2) using nested cross-validation and corrected paired t-test, I have come to an interesting conclusion.

- XGBoost with feature selection drastically reduced the feature space to only 3 out of 12 features (age, priors_count, and weighted_criminal_load, a feature generated by add_engineered_features()), maintaining a competitive ROC-AUC of 0.726, a value very similar to the full model (0.727). Since the statistical test yielded a p-value of 0.5415 (p > 0.05), the performance difference is not statistically significant. Consequently, I chose to keep feature selection as improves simplicity and interpretability without sacrificing performance.

- Then, I also tested feature selection on my previous best model: HistGradientBoosting with min_votes=1, which slightly decreased performance from 0.727 to 0.724 (p = 0.1270, 4/5 folds winning). Although the difference is not statistically significant, the feature selection process retained 4 out of 12 features (age, priors_count, high_priors_flag, and weighted_criminal_load, last two also generated by add_engineered_features()).

- Ultimately, although the full HistGradientBoosting achieved a raw ROC-AUC of 0.727, I decided to prioritize the pruned XGBoost configuration (0.726) as my final model. Given the statistical evidence (p-value of 0.5415), XGBoost offers an optimal trade-off: it achieves extreme simplicity and compactness by using only 3 features instead of 12, making it far easier to interpret without any loss in predictive power.

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 9 (Beyond COMPAS - Option A)

Scoreboard (runs on the same data and metric; best first)
            run                  model  tuned feature_selection  roc_auc   std  untuned  floor
20261113_141954 hist_gradient_boosting   True       min_votes 2    0.914 0.009    0.910  0.500
20261113_135832                xgboost   True       min_votes 1    0.911 0.012    0.904  0.500
20261113_143231      gradient_boosting   True       min_votes 1    0.910 0.010    0.912  0.500
20261113_151129  oblique_random_forest   True       min_votes 2    0.910 0.010    0.902  0.500
20261113_125240 hist_gradient_boosting  False       min_votes 2    0.910 0.009    0.910  0.500
20261113_144906               adaboost   True       min_votes 2    0.909 0.012    0.901  0.500

--- Validação da Limpeza (Adult) ---
Missing em workclass: 379 -> Esperado: 379
Missing em occupation: 381 -> Esperado: 381
Missing em native_country: 86 -> Esperado: 86
Total de '?' residuais: 0 -> Esperado: 0

TO RUN MY NEW CONFIG: python main.py config_adult.yaml

Conclusions:

- I decided to run the following 5 models: `hist_gradient_boosting`, `xgboost`, `gradient_boosting`, `oblique_random_forest`, and `adaboost`, as they had proven to be the strongest performers on the COMPAS dataset. The top-performing model was tuned `hist_gradient_boosting`, which achieved an ROC-AUC of 0.914 (Target: ≥ 0.90), an accuracy of 0.863 (Target: ≥ 0.855) and a F1 Score of 0.681 (Target: ≥ 0.66), all values above the targets. Also, all 5 models performed very well with a ROC-AUC between 0.909–0.914. 

- Concerning the sensitive attributes (`sex`, `race`) I chose `sex` as the audited sensitive attribute to evaluate gender wage disparity, which is a historically significant bias in the income data. `race` initially was retained in the feature set, but then feature selection pruned it, demonstrating that race was not needed to reach top predictive performance.

- About the other features, `VoteSelector` pruned 30 out of 38 features, retaining only 5 numeric: `age`, `education_num`, `capital_gain`, `capital_loss`, `hours_per_week` and 3 categorical: `marital_status`, `occupation`, `relationship`. All 25 undocumented, anonymized columns (`v01` through `v25`) were automatically dropped, along with noisy columns like `native_country` and `workclass`, retaining only the fundamental drivers of income and protecting the model against overfitting on noise columns.

| What Broke | Why It Broke | How It Was Fixed |
| :--- | :--- | :--- |
| Config path | `main.py` defaulted exclusively to `config.yaml`. | Enabled passing alternative config files directly from the command line (`sys.argv[1]`). |
| Single-file vs Two-file Dataset | COMPAS used a single full dataset requiring an internal `split_dev_test()`; Adult Income comes with the initial split already defined into 2 separate files (`adult_train.csv` and `adult_new.csv`) | Added an `if/else` check: if `test_path` exists, it loads the external test file directly and restricts `drop_duplicate_rows()` strictly to train; otherwise, it uses `split_dev_test()` to split the single file, as before. |
| COMPAS columns in evaluation | `fairness_report()` explicitly queried `score_text` and COMPAS targets. | Added `if "score_text" in df.columns:` and read sensitive attributes from each config. |
| COMPAS feature engineering | `add_engineered_features()` was specific, designed with features from the COMPAS dataset | Added a configuration switch in each config (`preprocessing: add_engineered_features: false/true`). |
| Missing values | Adult encodes missing entries as `"?"` instead of native `NaN`. | Added `"?"` to `placeholder_tokens` and mapped `"?": null` in `canonical_categories`. |
| Validity rules | COMPAS specified `age: min 18`, which would incorrectly discard 74 valid 17-year-olds. | Configured dataset-specific validity rules (`age: 17–90`, `hours_per_week: 1–99`). |

- The hardest assumption was recognizing that preprocessing and evaluation steps assumed a single-file dataset and COMPAS-specific columns. Additionally, ensuring that the cleaning function never dropped rows from `adult_new.csv`.

- It was possible to hit the target scores thanks to: the robust target encoding for categorical variables with lots of categories, and tuning the Hist Gradient Boosting model using nested cross-validation. On top of that, feature selection successfully got rid of useless noise, allowing the model to focus purely on what actually matters for predicting income.

- Predictions for `adult_new.csv` were saved with exactly 2,000 rows containing `id`, `probability`, and `prediction` in `results_adult/predictions_{model}.csv`.

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 10 

Scoreboard (runs on the same data and metric; best first)
            run                  model  tuned       imputer feature_selection  roc_auc   std  untuned  floor
20261119_110438      gradient_boosting  False        median       min_votes 2    0.723 0.013    0.723  0.500
20261119_111127      gradient_boosting  False     iterative       min_votes 2    0.722 0.011    0.722  0.500
20261119_111029      gradient_boosting  False           knn       min_votes 2    0.722 0.010    0.722  0.500
20261119_111434      gradient_boosting  False random_forest       min_votes 2    0.720 0.012    0.720  0.500

Imputer Comparison: GradientBoosting - KNN vs Median
Mean Difference: -0.0008
Wins: 2/5
t-statistic: -0.5230
p-value: 0.6286
----------------------------------------
Imputer Comparison: GradientBoosting - Iterative vs Median
Mean Difference: -0.0008
Wins: 1/5
t-statistic: -0.4995
p-value: 0.6436
----------------------------------------
Imputer Comparison: GradientBoosting - Random Forest vs Median
Mean Difference: -0.0032
Wins: 0/5
t-statistic: -1.2039
p-value: 0.2950
----------------------------------------

Conclusions:

- Since tuning wasn't mandatory, I chose gradient_boosting, as it had been my best untuned model so far.

- All four imputation strategies scored between 0.720 and 0.723 ROC-AUC compared to the 0.5 baseline. In the corrected paired t-tests against median, none of the more complex methods beat it: knn (-0.0008, p = 0.6286), iterative (-0.0008, p = 0.6436), and random_forest (-0.0032, p = 0.2950) all showed small negative differences with no statistical significance. 

- So, I decide to keep median because it achieved the highest mean ROC-AUC (0.723) while staying fast, simple, and free of unnecessary computational overhead.

- Command to get predictions: python predict.py data/compas_new_people.csv predictions.csv. And It contains exactly 20 rows with id, probability and predictions:

id,probability,prediction
900001,0.4422095259406187,0
900002,0.2859004596517529,0
900003,0.3364652144345525,0
900004,0.49114438761844287,0
900005,0.37532732282800235,0
900006,0.6622890845379352,1
900007,0.3856072435612667,0
900008,0.5201656504300379,1
900009,0.18434116725120606,0
900010,0.32438682368293226,0
900011,0.20154336051353794,0
900012,0.8947453503988884,1
900013,0.4556173973413898,0
900014,0.7485926274220688,1
900015,0.43633120551214843,0
900016,0.43633120551214843,0
900017,0.7427114923606175,1
900018,0.28519695049895216,0
900019,0.396928554645407,0
900020,0.4047189895341627,0

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 11

- Guess before running: I don't expect anomaly scores to meaningfully improve the model on COMPAS, nor that the reoffenders are outliers, because we saw in Notebook 10 (y_dev.mean() = 0.451) that reoffending happens in roughly 45% of the development set, so it is a common outcome rather than a rare anomaly. Also, being "unusual" in the data doesn't mean someone will reoffend, some rare or unusual profiles are probably low-risk or don't reoffend at all.

Scoreboard (runs on the same data and metric; best first)
            run                  model  tuned       imputer feature_selection  roc_auc   std  untuned  floor
20261125_115206      gradient_boosting  False        median             none       min_votes 2    0.723 0.013    0.723  0.500
20261125_115306      gradient_boosting  False        median              lof       min_votes 2    0.721 0.013    0.721  0.500
20261125_115235      gradient_boosting  False        median isolation_forest       min_votes 2    0.721 0.013    0.721  0.500

Development set: 5771 people; top 5%: 289; overall reoffending rate: 45.07% (notebook 10)
 - isolation_forest:
  Top 5%: 202/289 reoffended (69.90%)
  Other 95%: 2399/5482 reoffended (43.76%)
 - lof:
  Top 5%: 147/289 reoffended (50.87%)
  Other 95%: 2454/5482 reoffended (44.76%)

Anomalies Treatment Comparison: GradientBoosting - None vs Isolation Forest
Mean Difference: 0.0022
Wins: 4/5
t-statistic: 0.8703
p-value: 0.4332
----------------------------------------
Anomalies Treatment Comparison: GradientBoosting - None vs LOF
Mean Difference: 0.0014
Wins: 3/5
t-statistic: 0.4522
p-value: 0.6746
----------------------------------------
Anomalies Treatment Comparison: GradientBoosting - Isolation Forest vs LOF
Mean Difference: -0.0008
Wins: 2/5
t-statistic: -0.4043
p-value: 0.7067

id,probability,prediction
900001,0.4538473001312286,0
900002,0.3754466010397152,0
900003,0.37228633086228025,0
900004,0.5019884061451739,1
900005,0.3670461246809457,0
900006,0.6426607432135021,1
900007,0.4150849486787651,0
900008,0.43461867719511443,0
900009,0.16516577421680048,0
900010,0.3162420143327185,0
900011,0.18671614942320183,0
900012,0.8887670662080001,1
900013,0.48046222695595125,0
900014,0.7147941643905384,1
900015,0.4434098012648645,0
900016,0.4434098012648645,0
900017,0.6852660071428545,1
900018,0.20150163123265827,0
900019,0.3041124125979721,0
900020,0.3904159108252164,0

- The results support my guess that adding the anomaly score does not meaningfully improve this model. The run with anomaly: none had the highest mean ROC-AUC (0.723), compared with 0.721 for both Isolation Forest and LOF. However, the corrected paired tests were not statistically significant (p = 0.4332 for none vs Isolation Forest; p = 0.6746 for none vs LOF), so there is no statistical evidence that a specific method helps or harms performance.

- The reoffending rate among the top 5% most unusual people depends strongly on the detector: much higher for Isolation Forest (69.90% vs. 43.76% for everyone else), but only slightly higher for LOF (50.87% vs. 44.76%). So, Isolation Forest outliers are more associated with reoffending, but outliers are not the same as reoffenders. 

- Basically, the two methods detect different kinds of unusual profiles, and neither score adds a clear ROC-AUC gain, meaning that my guess was right about model performance and about outliers not being equal to reoffenders, even though Isolation Forest still caught a higher share of reoffenders in its top 5%.

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

-> CLASS - WEEK 13


| Feature | Permutation Importance (ROC-AUC drop ± std) | Mean \|SHAP\| (prob. change) |
|---|---|---|
| `priors_count` | 0.0908 ± 0.0273 | 0.0742 |
| `weighted_criminal_load` | 0.0745 ± 0.0154 | 0.0829 |
| `age` | 0.0616 ± 0.0082 | 0.0756 |
| `anomaly_score` | — (not an original column) | 0.0261 |
| `high_priors_flag` | 0.0143 ± 0.0067 | — (dropped by VoteSelector) |


Row 2656: probability 0.188
  SHAP (base 0.480 + contributions = probability):
    weighted_criminal_load         -0.215
    age                            -0.113
    anomaly_score                  +0.032
    priors_count                   +0.004
  LIME (local linear model, fidelity R2 0.14):
    0.00 < weighted_criminal_load <= 0.05 -0.123
    age > 42.00                    -0.110
    0.00 < priors_count <= 2.00    -0.036
    juv_other_count <= 0.00        -0.015
    sex=Male                       +0.010

Row 9783: probability 0.770
  SHAP (base 0.480 + contributions = probability):
    weighted_criminal_load         +0.135
    priors_count                   +0.082
    age                            +0.074
    anomaly_score                  -0.002
  LIME (local linear model, fidelity R2 0.53):
    priors_count > 4.00            +0.225
    age <= 25.00                   +0.190
    weighted_criminal_load > 0.13  +0.180
    juv_misd_count <= 0.00         -0.023
    c_charge_degree=F              +0.011


Conclusions:

- Both permutation importance and mean |SHAP| select the exact same top 3 features (priors_count, weighted_criminal_load, and age), just in a different order (priors_count > weighted_criminal_load > age in permutation importance vs. weighted_criminal_load > age > priors_count in SHAP). The ranking differs because weighted_criminal_load is derived from priors_count and age (so correlated features split importance across close scores and error bars) and because permutation importance checks how much accuracy drops when shuffling original columns, while SHAP looks at how much each kept feature shifts the predicted probability on average.

- Feature directions are intuitive across the model and beeswarm plot: more prior offenses and a higher weighted_criminal_load increase predicted reoffending risk, while older age lowers it. Only 4 of the 13 features (age, priors_count, weighted_criminal_load, and anomaly_score) were kept by VoteSelector for SHAP, and anomaly_score has no permutation score because it is created inside the pipeline rather than being an original column.

- For Row 2656 (low probability of 0.188 vs. 0.480 baseline), SHAP shows risk is pushed down mainly by a very low weighted_criminal_load (-0.215) and older age (age = 58, -0.113), while anomaly_score (+0.032) and priors_count = 1 (+0.004) have minimal impact. Here, SHAP and LIME agree on the main downward drivers (weighted_criminal_load <= 0.05 and age > 42), but LIME's fidelity R² is only 0.14 (with a local prediction around 0.31 vs. 0.188), so LIME is too unreliable here.

- For Row 9783 (high probability of 0.770 vs. 0.480 baseline), SHAP shows risk is pushed up by a high weighted_criminal_load (+0.135), 6 prior offenses (+0.082), and young age (age = 23, +0.074), with anomaly_score (-0.002) nearly neutral. Here, LIME agrees well on the top 3 risk factors (priors_count > 4, age <= 25, weighted_criminal_load > 0.13) and has a much better fidelity R² of 0.53, making it usable only as a secondary check since it still overestimates the probability (~0.94 vs. 0.770) and gives small weights to features dropped by VoteSelector (juv_misd_count and c_charge_degree), leaving SHAP as the more trustworthy explanation.