import pandas as pd
import numpy as numpy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import acccuracy_score
from fairlearn.metrics import MetricFrame,selection_rate_difference
from fairlearn.preprocessing import CorrelationRemover
from diffprivlib.models import LogisticRegression as DPLoReg
import shap
np.random.seed(42)
n_samples=1000
gender=np.random.binomial(1,0,5,n_samples)
income=np.random.normal(50000,15000,n_samples)
income=income+(gender*10000)
loan_approved=(income+np.random.normal(0,10000,n_samples)>55000).astype(int)
data=pd.DataFrame({'gender':gender,'income':income,'loan_approved':loan_approved})
x=data[['gender','income']]
y=data['loan_approved']
sensitive_feature=data['gender']
x_train,x_test,y_train,y_test,s_train,s_test=train_test_split(x,y,sensitive_feature,test_size=0.3,random_state=42)
scaler=StandardScaler()
x_train_scaled=scaler.fit_transform(x_train)
x_test_scaled=scaler.transform(x_test)
lr=LogisticRegression(solver='liblinear')
lr.fit(x_train_scaled,y_train)
preds=lr.predict(x_test_scaled)
print("---Initial Model (Before Fairness & Privacy) ---")
print(f"Accuracy: {acccuracy_score(y_test,preds):.2f}")
sr_diff=selection_rate_difference(y_test,preds,sensitive_features=s_test)
print(f"Selection Rate Difference (Bias): {sr_diff:.2f}")
cr=CorrelationRemover({sensitive_feature_ids=='gender'})
x_train_fair=cr.fit_tranform(x_train)
x_test_fair=cr.transform(x_test)
dp_lr=DPLoReg(epsilom=1.0,data_norm=10)
dp_lr.fit(x_train_fair,y_train)
dp_preds=dp_lr.predict(x_test_fair)
print("---Model After Fairness Mitigation & Differential Privacy---")
dp_sr_diff=selection_rate_difference(y_test,dp_preds,sensitive_features=s_test)
print(f"New Selection Rate Difference: {dp_sr_diff:.2f}")
print("\n---Explainability (SHAP) values---")
explainer=shap.LinearExplainer(dp_lr,x_train_fair)
shap_values=explainer.shap_values(x_test_fair)
shap.summary_plot(shap_values,x_test_fair,feature_names=['gender','income'],plot_type="bar")
x_test_corrupted=x_test_fair.copy()
x_test_corrupted[:,1]=x_test_corrupted[:,1]+np.random.normal(0,5,x_test_corrupted.shape[0])
robust_preds=dp_lr.predict(x_test_corrupted)
print("\n --- Robustness Test---")
print(f"Accuracy with corrupted data:{acccuracy_score(y_test,robust_preds):.2f}")
print("The DP Model should show similar performance despite noise")