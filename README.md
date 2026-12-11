# Ad click prediction: WNS Analytics Wizard 2019

Our team's (*Team Juventus*) solution for the **WNS Analytics Wizard 2019** hackathon on
Analytics Vidhya: predict whether a user will click on an ad impression shown in a mobile app,
using that user's browsing history. Submissions were scored on **ROC-AUC**.

## Data

- `train.csv` / `test.csv`: ad impressions (`impression_id`, `user_id`, `app_code`,
  `os_version`, `is_4G`, `impression_time`), with the target `is_click` in train
- `view_log.csv`: every product page a user viewed, with timestamps
- `item_data.csv`: product attributes (price, categories, product type)

The data isn't redistributed here. The scripts expect it in an `inputs/` folder.

## Approach

**1. EDA** ([`EDA_tmp.ipynb`](EDA_tmp.ipynb))

Click-through rate (CTR) by hour, day of week, app, OS version and network type. The highest CTRs
were at hours 3, 4, 17 and 21, and on weekends.

**2. Feature engineering** ([`11`](11.basic_model.py) → [`12`](12.basic_model.py) →
[`13.basic_model.py`](13.basic_model.py), each script building on the previous one)

- Target-encoded CTR features for hour, weekday, app code, OS version and 4G, alone and in
  combination with the user
- Calendar features from `impression_time`
- **Leak-free browsing-history features:** for each impression, only view-log events at least
  `lag_days` *before* it are used. From those:
  - number of page visits in the last *n* days
  - visits per product category in the last *n* days
  - unique items viewed, and their average price

**3. Models** ([`Model_training.ipynb`](Model_training.ipynb),
[`model_training_v2.ipynb`](model_training_v2.ipynb))

Logistic regression and random forest as baselines, then XGBoost and LightGBM. XGBoost was
tuned to `max_depth=2, min_child_weight=3, gamma=0.3, reg_alpha=0.1, learning_rate=0.01`.

## Takeaways

- Time-lagging the view-log features stopped future information leaking into training rows,
  so local validation stayed honest.

## Stack

Python · pandas · scikit-learn · XGBoost · LightGBM · seaborn
