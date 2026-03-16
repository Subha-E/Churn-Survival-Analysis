# %%
import pandas as pd
import numpy as np

# %%
df = pd.read_csv("Telco-Customer-Churn.csv")
df.head()

# %%
df.info() # 7043 rows

# %%
print(df.shape)
df.dtypes

# %%
#Converting total charges to numeric

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

df["TotalCharges"].isnull().sum()

# %%
df.dtypes

# %%
#dropping missing rowa

df = df.dropna()
df.shape

# %%
#converting churn to numeric and taking the count
df["Churn"] = df["Churn"].map({"Yes":1, "No":0})

df["Churn"].value_counts()

# %%
#Survival Analysis

duration_col = "tenure"
event_col = "Churn"

df[[duration_col, event_col]].head()

# 0 stands for active 
# 1 customer churned
# tenure has the number of months

# %% [markdown]
# Survival Analysis Setup

# %%
pip install lifelines

# %% [markdown]
# Kaplan Meier Survival Curve -Shows probability of customers remaining active over time.

# %%
# Kaplan-Meier
from lifelines import KaplanMeierFitter
import matplotlib.pyplot as plt

kmf = KaplanMeierFitter()

kmf.fit(
    durations=df[duration_col],
    event_observed=df[event_col]
)

kmf.plot_survival_function()
plt.title("Customer Survival Curve")
plt.xlabel("Tenure (Months)")
plt.ylabel("Survival Probability")
plt.show()

# %%
kmf.survival_function_.head(10)   # month wise percentage of active customers

# %%
kmf.survival_function_.tail(10)

# %% [markdown]
# ## Survival Analysis by Contract Type
# 
# Different contract types influence customer retention. 
# This analysis compares survival probability across contract categories.

# %%
for contract_type in df["Contract"].unique():
    
    mask = df["Contract"] == contract_type
    
    kmf.fit(
        durations=df["tenure"][mask],
        event_observed=df["Churn"][mask],
        label=contract_type
    )
    
    kmf.plot_survival_function()

plt.title("Customer Survival by Contract Type")
plt.xlabel("Tenure (Months)")
plt.ylabel("Survival Probability")

plt.legend()

plt.show()

# %% [markdown]
# Feature Engineering

# %%
df["AvgCharges"] = df["TotalCharges"] / (df["tenure"] + 1)

df["CLV_proxy"] = df["MonthlyCharges"] * df["tenure"]

# %% [markdown]
# Feature Encoding

# %%
df = df.drop("customerID", axis=1)

df = pd.get_dummies(df, drop_first=True)
df.head()
# categorical columns -> numeric

# %%
df.dtypes.value_counts()

# %%
# coverting bool to numeric

bool_cols = df.select_dtypes(include="bool").columns

df[bool_cols] = df[bool_cols].astype(int)

df.dtypes.value_counts()

# %%
df.head()

# %%
pip install scikit-survival

# %%
print(df.columns)

# %%
from sklearn.model_selection import train_test_split

train_df, test_df = train_test_split(
    df,
    test_size=0.3,
    random_state=42
)

# %% [markdown]
# Survival Data Structure

# %%
from sksurv.util import Surv

train_df["Churn"] = train_df["Churn"].astype(bool)
test_df["Churn"] = test_df["Churn"].astype(bool)

y_train_surv = Surv.from_dataframe(
    event="Churn",
    time="tenure",
    data=train_df
)

y_test_surv = Surv.from_dataframe(
    event="Churn",
    time="tenure",
    data=test_df
)

X_train = train_df.drop(columns=["Churn","tenure"])
X_test = test_df.drop(columns=["Churn","tenure"])

# %%
from sksurv.ensemble import RandomSurvivalForest   # predicts risk over time

rsf = RandomSurvivalForest(
    n_estimators=200,
    min_samples_split=10,
    min_samples_leaf=15,
    random_state=42
)

rsf.fit(X_train, y_train_surv)

# %% [markdown]
# Model Evaluation

# %%
from sksurv.metrics import concordance_index_censored

pred = rsf.predict(X_test)

c_index = concordance_index_censored(
    test_df['Churn'],
    test_df['tenure'],
    pred
)

print("RSF Test C-index:", c_index[0])

# %%
from sksurv.metrics import integrated_brier_score

# Predict survival functions
surv_fns = rsf.predict_survival_function(X_test)

# Time grid for evaluation
times = np.arange(1, test_df["tenure"].max())

# Convert survival functions into probability matrix
surv_probs = np.asarray([[fn(t) for t in times] for fn in surv_fns])

# Compute Integrated Brier Score
ibs = integrated_brier_score(
    y_train_surv,
    y_test_surv,
    surv_probs,
    times
)

print("Integrated Brier Score:", ibs)

# %% [markdown]
# Risk Score Prediction

# %%
risk_scores = rsf.predict(X_test)
test_results = test_df.copy()
test_results["risk_score"] = risk_scores

# Higher risk score = higher churn risk
test_results = test_results.sort_values(by="risk_score", ascending=False)

# top 10 customers exepected to churn
test_results.head(10)

# %% [markdown]
# Risk Segmentation

# %%
test_results["risk_group"] = pd.qcut(
    test_results["risk_score"],
    q=3,
    labels=["Low Risk", "Medium Risk", "High Risk"]
)
test_results["risk_group"].value_counts()

# %% [markdown]
# Survival Curve by Risk Group

# %%
from sksurv.nonparametric import kaplan_meier_estimator
for group in ["Low Risk","Medium Risk","High Risk"]:

    mask = test_results["risk_group"] == group

    time, survival_prob = kaplan_meier_estimator(
        test_results["Churn"][mask].astype(bool),
        test_results["tenure"][mask]
    )

    plt.step(time, survival_prob, where="post", label=group)

plt.legend()
plt.xlabel("Months")
plt.ylabel("Survival Probability")
plt.title("Survival by Risk Group")

plt.show()

# %% [markdown]
# Predict New Customer

# %%
new_customer = {
    "gender":"Female",
    "SeniorCitizen":0,
    "Partner":"Yes",
    "Dependents":"No",
    "MonthlyCharges":70.5,
    "TotalCharges":350,
    "Contract":"Month-to-month",
    "InternetService":"Fiber optic"
}

new_df = pd.DataFrame([new_customer])

new_df = pd.get_dummies(new_df)

new_df = new_df.reindex(columns=X_train.columns, fill_value=0)

risk_score = rsf.predict(new_df)

print("Predicted Risk Score:", risk_score[0])

# %%
surv_fn = rsf.predict_survival_function(new_df)

times = rsf.unique_times_

survival_prob = surv_fn[0](times)

plt.step(times, survival_prob, where="post")

plt.xlabel("Months")
plt.ylabel("Survival Probability")

plt.title("Predicted Survival Curve")

plt.show()

# %%
# SURVIVAL PROBABILITY AT SPECIFIC TIME POINTS

time_points = [6, 12, 24]

for t in time_points:
    prob = surv_fn[0](t)
    print(f"Probability customer survives {t} months: {prob:.3f}")

# %% [markdown]
# CoxNet Survival Model

# %%
# Remove constant columns
X_train = X_train.loc[:, X_train.nunique() > 1]
X_test = X_test[X_train.columns]

# %%
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# %%
# Remove zero variance columns after scaling
var = np.var(X_train_scaled, axis=0)
mask = var > 0

X_train_scaled = X_train_scaled[:, mask]
X_test_scaled = X_test_scaled[:, mask]

# %%
from sksurv.linear_model import CoxnetSurvivalAnalysis

cox = CoxnetSurvivalAnalysis(
    l1_ratio=0.5,
    fit_baseline_model=True
)

cox.fit(X_train_scaled, y_train_surv)

# %%
cox_risk = cox.predict(X_test_scaled)

# %%
from sksurv.metrics import concordance_index_censored

cox_cindex = concordance_index_censored(
    y_test_surv["Churn"],
    y_test_surv["tenure"],
    cox_risk
)

print("CoxNet C-index:", cox_cindex[0])

# %% [markdown]
# Integrated brier Score

# %%
#Predict survival functions
cox_surv_fns = cox.predict_survival_function(X_test_scaled)

# %%
# Convert Survival Functions to Probability Matrix
# Define evaluation times
times = np.arange(1, test_df["tenure"].max())

# Convert StepFunctions to probability matrix
cox_surv_probs = np.asarray([[fn(t) for t in times] for fn in cox_surv_fns])

# %%
from sksurv.metrics import integrated_brier_score

cox_ibs = integrated_brier_score(
    y_train_surv,
    y_test_surv,
    cox_surv_probs,
    times
)

print("CoxNet Integrated Brier Score:", cox_ibs)

# %% [markdown]
# Model Comparison

# %%
comparison = pd.DataFrame({
    "Model": ["Random Survival Forest", "CoxNet Survival Model"],
    "C-index": [c_index[0], cox_cindex[0]]
})

print("Model Performance Comparison")
print(comparison)

# %%
comparison = pd.DataFrame({
    "Model": ["Random Survival Forest", "CoxNet Survival Model"],
    "C-index": [c_index[0], cox_cindex[0]],
    "Integrated Brier Score": [ibs, cox_ibs]
})

print(comparison)


