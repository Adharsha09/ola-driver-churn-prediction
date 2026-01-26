### ola-driver-churn-prediction
**Project Overview**

Predicting driver attrition is critical for ride-hailing platforms like Ola, where high churn leads to increased hiring costs and service instability.

This project builds an end-to-end machine learning pipeline to predict driver churn using ensemble learning techniques, enabling proactive retention strategies through data-driven insights.

**Business Objective**

Identify drivers who are likely to churn

Understand key behavioral and operational drivers of attrition

Support retention strategies such as incentives, training, and engagement programs

**Dataset Description**

The dataset contains monthly operational and demographic information of Ola drivers.

**Key Features:**

Driver demographics (Age, Gender, Education)

Operational metrics (Total Business Value, Quarterly Rating)

Employment lifecycle (Joining Date, Last Working Date)

Performance indicators (Grade, Designation, Rating Trends)

**Target Variable:**

Churn

0 → Active driver

1 → Churned driver

**Exploratory Data Analysis (EDA)**

Analyzed driver demographics, income distribution, and tenure patterns

Identified high churn among early-tenure and low-income drivers

Observed city-level churn hotspots

Detected strong relationship between performance ratings and retention

**Feature Engineering**

Key engineered features include:

Days_in_Org – Total tenure of driver

Rating_Trend – Improvement or decline in performance

Salary_Raise – Indicator of income growth

Age Groups – Young, Middle-aged, Senior

Temporal Features – Month, Year, Reporting count

**Data Preprocessing**

Handled missing values using group-wise imputation

Converted date columns into meaningful tenure metrics

Treated outliers using IQR-based capping

Addressed class imbalance using SMOTE

Applied Ordinal Encoding where feature order was meaningful

**Modeling Approach**

The following ensemble models were trained and evaluated:

**Model	Description**
Random Forest	Robust baseline ensemble
Gradient Boosting	Sequential error minimization
XGBoost	High-performance tree boosting
LightGBM	Efficient gradient boosting

Hyperparameter tuning was performed using RandomizedSearchCV with Stratified K-Fold Cross-Validation.

**Model Evaluation**

Models were evaluated using:

Accuracy

Precision & Recall

ROC-AUC

Precision-Recall Curve

Key Results:

ROC-AUC ≈ 0.98 across all ensemble models

Strong recall for churned drivers (critical for retention use-cases)

Comparable performance across XGBoost, GBDT, and LightGBM

**Feature Importance Insights**

Top predictors of churn:

Quarterly Rating

Driver Tenure (Days in Organization)

Total Business Value

Reporting Duration

Performance Trends

Low-impact features:

Gender

Education Level

Salary Raise (rare but highly influential when present)

**Business Recommendations**

Strengthen onboarding programs for early-tenure drivers

Implement performance-linked incentives

Focus retention efforts on high-value drivers

Introduce targeted city-level retention strategies

Invest in training programs to improve driver ratings

ola-driver-churn-prediction/
│
├── data/
│   └── ola_driver_data.csv
│
├── notebooks/
│   └── ola_driver_churn_analysis.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── modeling.py
│   └── evaluation.py
│
├── reports/
│   └── business_insights.pdf
│
├── requirements.txt
└── README.md


git clone https://github.com/Adharsha09/ola-driver-churn-prediction.git
cd ola-driver-churn-prediction
pip install -r requirements.txt

jupyter notebook notebooks/ola_driver_churn_analysis.ipynb

### Tools & Technologies

Python

Pandas, NumPy

Matplotlib, Seaborn

Scikit-learn

XGBoost, LightGBM

Imbalanced-learn (SMOTE)

### Key Takeaways

Ensemble learning significantly improves churn prediction accuracy

Business-aligned features drive stronger model performance

Early-stage intervention is critical to reducing attrition

**👤 Author**

Adharsha T.N.
Data Scientist | ML & Analytics
(Scaler DSML Program)

**License**
This project is for educational and portfolio purposes.