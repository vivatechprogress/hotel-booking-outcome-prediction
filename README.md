# Hotel Booking Outcome Prediction

**Boston University | MS in Business Analytics | BA810 Supervised Machine Learning | Team project, December 2026**

## Business problem

A reservation can end in a completed stay, cancellation, or no-show. Predicting these three outcomes at booking time helps hotel revenue managers plan room allocation, overbooking, and deposits. A missed no-show and an unnecessary warning have different operational and financial consequences, so accuracy alone is inadequate.

## Course project

The team worked with 119,386 cleaned reservations from two hotels in Portugal (2015–2017). About 63% of bookings were completed, 36% canceled, and 1% were no-shows. The shared design used a stratified 75/25 train/test split, five-fold cross-validation on training data, and a three-class cost matrix based on assumed booking values. We excluded nine potentially leakage-prone columns and encoded categorical predictors within the modeling pipeline.

### My contribution

- Exploratory data analysis and experimental design, in collaboration with teammates.
- Naive Bayes modeling and a seven-model stacking ensemble using out-of-fold predictions.
- Nested cross-validation for the stack to reduce indirect leakage between base and meta-models. Base model hyperparameters had been selected earlier, rather than retuned within every outer fold, so CV was not a fully unbiased estimate.
- Class imbalance experiments comparing oversampling, undersampling, class weights, and probability correction after resampling; evaluation across precision, recall, PR-AUC, and estimated misclassification cost.

## Recorded team results

| Model | Estimated test cost / booking (€) | Balanced accuracy |
|---|---:|---:|
| Stacking (seven base models) | 15.6 | 0.645 |
| **Random Forest (recommended)** | **15.9** | **0.648** |
| Gradient Boosting | 17.4 | 0.643 |
| Decision Tree | 19.1 | 0.621 |
| K-Nearest Neighbors | 22.7 | 0.563 |
| Logistic Regression | 23.4 | 0.552 |
| Linear SVM | 23.6 | 0.535 |
| Naive Bayes | 31.7 | 0.480 |
| Baseline: always predict completed stay | 42.5 | 0.333 |

Values are rounded as presented in the final course slides. The recommended Random Forest reduced estimated misclassification cost per booking by approximately 63% against the baseline, with 86% accuracy and 0.89 macro ROC-AUC. No-show recall was only 24% (73 of 302), with 43% precision.

**Why not stacking?** Its estimated cost was about 2% lower than the Random Forest, but its inference was about 70 times slower in the team's measured environment (2.2 ms vs. 0.03 ms per booking). The simpler model had slightly higher balanced accuracy.

**Why not rebalance automatically?** Oversampling the no-show class to 3% with prior-probability correction had nearly the same estimated test cost as the original Random Forest. Without correction, the minimum-cost rule caught 90 rather than 73 no-shows, but precision decreased from 43% to 34%. This illustrates a practical trade-off rather than a clear overall gain. Undersampling performed worse in the experiment.

## Portfolio demonstration

`demo.py` is a separately written, reproducible illustration of the approach, not the submitted team notebook or the source of the course results above. It uses synthetic data by default; it also accepts a local copy of the public Hotel Booking Demand CSV, using a conservative subset of predictors. This keeps the example lightweight and avoids distributing other students' work or raw data.

```bash
python -m pip install -r requirements.txt
python demo.py
# Optional: provide the public CSV downloaded separately
python demo.py --csv hotels.csv
```

The example trains seven classifiers and a stack, evaluates the stack with outer cross-validation around its internal out-of-fold predictions, and compares a Random Forest with and without oversampling and prior correction. It uses an untouched test split. Demonstration metrics are independent of the original course benchmark; no reproduction of its exact numbers is claimed.

## Limitations and next steps

- About 37% of course-project test records had an identical record in training, making results potentially optimistic. In future, use grouped duplicate-safe splits and a temporal holdout.
- No-show class was rare; a model should not be treated as a reliable autonomous decision rule.
- Costs were illustrative assumptions, not realized savings or actual hotel financial data.
- Two hotels and historical data limit generalizability; validate on a wider population and real cost information.

## Data attribution

Antonio, N., de Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. The course used the TidyTuesday 2020-02-11 copy of that dataset. No original dataset, team notebook, or submitted slides are redistributed here.
