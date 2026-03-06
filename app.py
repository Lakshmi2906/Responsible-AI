# import sklearn
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.datasets import load_iris
# import shap
# X,y=load_iris(return_X_y=True)
# model=RandomForestClassifier().fit(X,y)
# explainer=shap.TreeExplainer(model)
# shap_values=explainer.shap_values(X)
# class_idx=0
# shap.summary_plot(shap_values[class_idx],X)
# print("The 'Blackbox' is now interpretable!")


import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
import shap
X, y = load_iris(return_X_y=True)
model = RandomForestClassifier().fit(X, y)
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
idx = 0  
sv = shap_values[idx] if isinstance(shap_values, (list, tuple)) else shap_values
shap.summary_plot(sv, X)
print("The 'Blackbox' is now interpretable!")