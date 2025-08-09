import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import roc_auc_score, roc_curve
from snowflake.snowpark import Session

# Streamlit app title
st.title("Customer Churn Modeling with Snowflake and Streamlit")

# Snowflake connection
connection_parameters = st.secrets["snowflake"]
session = Session.builder.configs(connection_parameters).create()

# SQL query
query = """
SELECT 
    s.customer_id,
    d.income_range,
    d.education,
    d.age,
    CASE WHEN s.subscription_end_date >= '2025-01-01' THEN 1 ELSE 0 END AS renewed,
    COALESCE(SUM(a.num_sessions), 0) AS total_num_sessions,
    COALESCE(AVG(a.num_sessions), 0) AS avg_num_sessions,
    COALESCE(SUM(a.total_session_length), 0) AS gross_total_session_length,
    COALESCE(AVG(a.total_session_length), 0) AS avg_gross_total_session_length,
    COUNT(DISTINCT a.activity_date) AS active_days
FROM ol_subscriptions s
INNER JOIN ol_customer_demog d ON s.customer_id = d.customer_id
LEFT JOIN ol_customer_activity a
    ON s.customer_id = a.customer_id
    AND s.product = a.product
    AND a.activity_date BETWEEN '2024-01-01' AND '2024-12-31'
WHERE '2024-01-01' BETWEEN s.subscription_start_date AND s.subscription_end_date
GROUP BY s.customer_id, d.income_range, d.education, d.age, s.subscription_end_date
"""

# Run query
dataprep = session.sql(query)
model_df = dataprep.to_pandas()

# Preprocessing
model_df = model_df.drop(columns=['CUSTOMER_ID'])
categorical_cols = ['INCOME_RANGE', 'EDUCATION']
encoder = OneHotEncoder(drop='first', sparse_output=False)
encoded = encoder.fit_transform(model_df[categorical_cols])
encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(categorical_cols))
df_encoded = pd.concat([model_df.drop(columns=categorical_cols), encoded_df], axis=1)

# Modeling
X = df_encoded.drop(columns=['RENEWED'])
y = df_encoded['RENEWED']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_probs = rf_model.predict_proba(X_test)[:, 1]
rf_auc = roc_auc_score(y_test, rf_probs)

# Logistic Regression
logreg = LogisticRegression(max_iter=1000)
log_grid = {'C': [0.01, 0.1, 1, 10]}
log_cv = GridSearchCV(logreg, log_grid, scoring='roc_auc', cv=5)
log_cv.fit(X_train, y_train)
log_probs = log_cv.predict_proba(X_test)[:, 1]
log_auc = roc_auc_score(y_test, log_probs)

# ROC Curve
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
fpr_log, tpr_log, _ = roc_curve(y_test, log_probs)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_rf, tpr_rf, label=f"Random Forest AUC = {rf_auc:.2f}")
ax.plot(fpr_log, tpr_log, label=f"Logistic Regression AUC = {log_auc:.2f}")
ax.plot([0, 1], [0, 1], 'k--')
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve Comparison")
ax.legend()
ax.grid(True)

# Display results
st.pyplot(fig)
st.write(f"Random Forest AUC: {rf_auc:.4f}")
st.write(f"Logistic Regression AUC: {log_auc:.4f}")
