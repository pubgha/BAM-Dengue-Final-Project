# Dengue Outbreak Early-Warning System (BAM Project)

Forecast weekly dengue cases **4 weeks ahead** for San Juan and Iquitos (DengAI data), so hospitals and
vector-control teams can prepare before a wave peaks. Domain: Operations (public-health / hospital operations).
Supervised regression on time-series data.

## Files
| File | What it is |
|---|---|
| `Dengue_Outbreak_Forecasting_BAM.ipynb` | Main notebook, already executed: cleaning, non-graphical and graphical EDA, preprocessing, feature engineering, 7 models + 2 baselines, tuning, evaluation, predictions |
| `Dengue_Outbreak_Forecasting_BAM.py` | Same notebook as a plain Python script |
| `dengue_pipeline.py` | Shared cleaning + feature code, imported by both the notebook and the app |
| `app.py` | Streamlit dashboard: 6 pages (Business Problem, Graphical EDA, Methodology, Models Comparison, Results, Live Demo) |
| `dengue_features_train.csv`, `dengue_labels_train.csv` | Data |
| `model_results.csv`, `test_predictions.csv`, `alert_results.csv`, `best_model.json` | Outputs written by the notebook and read by the app |
| `.streamlit/config.toml` | Dashboard theme: Calibri font, navy sidebar, blue and mint colour scheme |
| `requirements.txt` | Packages for Streamlit Cloud |

## Run locally
```
pip install -r requirements.txt xgboost statsmodels seaborn jupyter
jupyter notebook Dengue_Outbreak_Forecasting_BAM.ipynb     # optional: re-run; outputs are already saved
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (about 10 minutes)
1. Create a **public GitHub repo** and upload every file in this folder (keep them at the top level, and keep the `.streamlit` folder so the theme is applied).
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**.
3. Choose the repo, branch `main`, main file `app.py`, click **Deploy**.
4. Copy the app URL into the project submission.

The app retrains the final Gradient Boosting model from the CSVs at start-up (a few seconds), so there is no pickle file to break across library versions.
