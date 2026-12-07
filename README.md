# Sydney Airbnb Price Prediction & Explainable AI

![Python](https://img.shields.io/badge/Python-ML-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-805AD5)
![Models](https://img.shields.io/badge/Experiments-28-16803C)

An end-to-end machine learning project that estimates nightly Airbnb listing prices in Sydney, Australia, and explains the factors behind each prediction.

**[Launch the live application](https://airbnb-predictor-alwdhia9cu375fcepzgnhm.streamlit.app/)** · [Analysis notebook](notebooks/ML_project.ipynb) · [Technical report](docs/project_report.md)

## Project at a glance

| Dataset | Modelling | Explainability |
| --- | --- | --- |
| 20,573 original listings | 14 model configurations | SHAP global and local explanations |
| 10,000 sampled listings | 28 model–feature set experiments | Geographic and property-level insights |
| 8,000 training / 2,000 test | 115 engineered-set features | Interactive Streamlit demo |

## Business problem

Short-term rental pricing depends on property capacity, location, amenities and booking conditions. This project explores how these variables can support data-informed pricing estimates and help users understand the drivers of predicted nightly rates. It estimates listing prices, not occupancy, revenue or optimal pricing.

## Live application

The Streamlit interface accepts property details, location, room type, guest capacity, amenities and booking requirements. It compares a feature-engineered Gradient Boosting prediction with a Linear Regression baseline and visualizes the strongest SHAP contributions for the selected listing.

## Machine learning workflow

```mermaid
flowchart TD
 A[Inside Airbnb data] --> B[Cleaning and exploratory analysis]
 B --> C[Raw and engineered feature sets]
 C --> D[Model training and tuning]
 D --> E[Target leakage audit and refitting]
 E --> F[Voting and stacking ensembles]
 F --> G[RMSE, MAE, MAPE and MCS]
 G --> H[SHAP interpretation]
 H --> I[Streamlit application]
```

### Data and feature engineering

Source: [Inside Airbnb](https://insideairbnb.com/get-the-data/), Sydney detailed listings, 16 June 2026 snapshot. Of 20,573 listings, 17,786 had valid prices; 10,000 were sampled with seed 42.

- **Preprocessing:** missing-value handling, price cleaning, categorical encoding and date transformations.
- **Geographic features:** Haversine distances to landmarks and approximate motorway entrances; a CBD-distance-based accessibility proxy.
- **Text features:** VADER sentiment and description length.
- **Amenities:** high- and low-price amenity indicators and counts, pool and fireplace flags.
- **Host and booking features:** host tenure, review timing, availability and minimum-night requirements.

### Models

| Family | Algorithms |
| --- | --- |
| Linear and regularized | Linear Regression, Ridge, Lasso, Elastic Net |
| Tree and boosting | Decision Tree, Random Forest, Gradient Boosting, XGBoost, LightGBM |
| Instance-based | K-Nearest Neighbors |
| Ensembles | Voting All, Voting Top 5, Stacking All, Stacking Top 5 |

Models were evaluated across raw and engineered feature sets. Randomized hyperparameter search used negative RMSE as its scoring objective.

## Results

Selected results from the notebook's final evaluation on the 2,000-listing test set (lower is better).

| Model | RMSE (AUD) | MAE (AUD) | MAPE |
| --- | ---: | ---: | ---: |
| Raw Voting All | **443.57** | 158.46 | 61.71% |
| Raw Stacking Top 5 | 472.95 | **143.71** | **45.51%** |
| Raw Random Forest | 484.25 | 146.93 | 48.84% |
| FE Gradient Boosting (deployed) | 496.41 | 156.01 | 59.97% |
| FE Linear Regression (baseline) | 465.15 | 219.25 | 95.38% |

Voting achieved the lowest test RMSE, while stacking achieved the lowest MAE and MAPE. Gradient Boosting had the lowest training RMSE and was selected for the explainable demo; it is not the lowest-test-error model.

The 90% Model Confidence Set analysis retained ensemble models and rejected linear models under absolute and percentage error losses. Squared-error loss did not distinguish models at that confidence level.

## Explainable AI

SHAP analysis of the feature-engineered Gradient Boosting model identifies bedrooms, bathrooms, guest capacity and geographic features as leading contributors to predictions. These are model associations, not causal effects.

![SHAP summary](images/shap_summary.png)

<details>
<summary>Explore additional visualizations</summary>

### Listing distributions
![Listing distributions](images/descriptive_distributions.png)

### Amenity analysis
![Amenity analysis](images/amenities_high_vs_low.png)

### SHAP dependence
![SHAP dependence](images/shap_dependence.png)

</details>

## Repository structure

```text
airbnb-predictor/
├── streamlit_app.py
├── model_artifacts.pkl
├── requirements.txt
├── requirements-notebook.txt
├── notebooks/
│   └── ML_project.ipynb
├── images/
├── docs/
│   └── project_report.md
└── README.md
```

## Run locally

```bash
git clone https://github.com/sivaranjaniganapathy/airbnb-predictor.git
cd airbnb-predictor
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Use the Python version and package versions of the working deployment, especially for the serialized scikit-learn models. Load pickle files only from trusted sources.

For the analysis, open the notebook in Google Colab. It uses Google Drive checkpoints and the dated Inside Airbnb download; access to that snapshot is required. Notebook dependencies are listed separately in `requirements-notebook.txt`. The supplied notebook does not contain the final artifact-export step.

## Limitations and next steps

- Extreme prices (up to AUD 34,315) were retained; prediction errors remain substantial.
- Two potentially target-derived fields were removed and models refitted. Initial tuning preceded this removal, and generic imputation preceded the split; a future evaluation should fit all preprocessing and tune models using training folds only.
- Geographic coordinates are approximate; the accessibility proxy is not the official Walk Score.
- The demo uses defaults for unentered features and is intended for exploratory estimates, not guaranteed pricing advice.
- Future work: leakage-safe pipelines, robust target transformations, temporal validation and prediction intervals.

## Data and research acknowledgements

The modelling approach draws on Milunovich & Nasrabadi (2026), *Airbnb pricing in Sydney: predictive modelling and explainable machine learning*, Applied Economics. [DOI](https://doi.org/10.1080/00036846.2024.2446593).

Additional methodological references: Hansen, Lunde & Nason (2011), *The Model Confidence Set*; Lundberg & Lee (2017), *A Unified Approach to Interpreting Model Predictions*.

Data: Inside Airbnb. This project is not affiliated with Airbnb or the cited authors. Source data is not bundled.
