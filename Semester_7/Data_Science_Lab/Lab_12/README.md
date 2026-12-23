# Lab 12: Bike Demand Planner

**Student:** Maiza Fatima (235205)

## User and decision
A bicycle rental operator's staff must decide when to arrange extra bicycles. The app gives an estimate of hourly rentals and an alert.

**Cutoff: 100 rentals per hour.** This is a scenario assumption: stations can serve about 100 rentals in an hour without extra bicycles. A missed shortage (lost riders) is assumed to cost more than an unnecessary delivery.

## Data
UCI Bike Sharing Dataset, `hour.csv` (Fanaee-T, 2013), Washington, D.C., 2011-2012: https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

Download it and place `hour.csv` in the project folder, next to `train_model.py`.

| Input | Unit / range |
|---|---|
| Hour | 0 to 23 |
| Weekday | Sunday to Saturday |
| Holiday | 0 or 1 |
| Temperature | °C (dataset value × 41) |
| Humidity | % (dataset value × 100) |

Target: rentals per hour (`cnt`). Alert label: 1 if `cnt` >= 100. `casual`, `registered`, `cnt` and `instant` are not inputs. In real use, temperature and humidity come from a weather forecast.

## Pandas findings
- 17,379 rows, 17 columns, 0 missing values, 0 duplicate rows.
- Removed 22 rows with 0% humidity because this is not physically realistic. Rows after cleaning: 17,357.
- Repeated rental counts at different times are valid and were kept.
- Mean training demand peaks at 17:00 (353), 18:00 (325) and 08:00 (276), and is lowest at 04:00 (5). So hour was one-hot encoded as a category.

## Split (time order, whole days)
| Part | Rows | Dates | Below 100 | 100 or more |
|---|---|---|---|---|
| Train (60%) | 10,391 | 2011-01-01 to 2012-03-14 | 4,857 | 5,534 |
| Validation (20%) | 3,502 | 2012-03-15 to 2012-08-07 | 1,021 | 2,481 |
| Test (20%) | 3,464 | 2012-08-08 to 2012-12-31 | 1,111 | 2,353 |

Preprocessing is inside each pipeline and fitted on training rows only. Seed: 42.

## Regression (validation)
| Model | MAE (rentals) |
|---|---|
| Linear Regression | 113.84 |
| Training median (111) baseline | 199.34 |

## Classifier comparison (validation)
Primary metric: **recall**, because a missed shortage is the costlier error.

| Classifier | Key settings | Recall | Precision | F1 | Trade-off |
|---|---|---|---|---|---|
| Logistic Regression | max_iter=2000, scaled | 0.921 | 0.963 | 0.941 | 196 missed, 89 false alerts |
| Decision Tree | depth 8, min leaf 20 | **0.969** | 0.924 | 0.946 | 76 missed, 197 false alerts |
| Random Forest | 200 trees, depth 12, min leaf 5 | 0.942 | 0.957 | 0.950 | 144 missed, 104 false alerts |
| SVM | RBF, C=1, scaled | 0.924 | 0.979 | 0.951 | 189 missed, 49 false alerts |

**Choice: Decision Tree.** It has the highest recall and misses the fewest shortages. It also gives the most false alerts, which we accept because a delivery is assumed to cost less than a shortage.

## Test results (used once)
- Linear Regression MAE: **122.85 rentals**
- Decision Tree: recall **0.867**, precision 0.932, F1 0.898

| | Predicted normal | Predicted high |
|---|---|---|
| Actual below 100 | 962 | 149 |
| Actual 100 or more | 314 | 2039 |

Test recall is lower than validation recall, so staff should not rely on the alert alone.

## Run
```
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```
Stop the server with Ctrl+C.

`app.py` uses `style.css`, `bike3d.html` and `.streamlit/config.toml` for the design. The 3D bicycle and fonts need an internet connection.

## Documented checks (Holiday = No)
| Case | Inputs | Expected | Direct Python result | App result |
|---|---|---|---|---|
| Below cutoff | 3, Tuesday, 10 °C, 70% | Normal | -24.12, class 0 | 0 rentals, Normal demand |
| At or above | 17, Tuesday, 25 °C, 50% | Alert | 378.46, class 1 | 378 rentals, High demand |
| Invalid | Hour 30, Tuesday, 25 °C, 50% | Error on Hour | Not run | Hour error, no prediction |

Linear Regression can give a negative number, so the app shows 0 in that case.

## A case to verify
21 August 2012, 06:00, Tuesday, 22.96 °C, 83%: the estimate is about 89 rentals (below 100), but the Decision Tree raises an alert. The actual count was 169. The two models learn different objectives, so staff should check the forecast, local events and current stock.

## Limitation
The data are from one city in 2011-2012 and use recorded weather, not forecasts. Demand grew over time and events are not included.

## Screenshots
Add the three images to a `screenshots` folder.

![Below cutoff](screenshots/below.png)
![At or above cutoff](screenshots/above.png)
![Invalid input](screenshots/invalid.png)

## AI use
Claude (Anthropic) was used to write the code and this README. The page design was based on an HTML mockup made with Google Stitch. I ran the project, took the screenshots and reviewed the results.
