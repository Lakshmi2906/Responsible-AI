import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
data=load_diabetes()
x=pd.DataFrame(data.data,columns=data.feature_names)
y=data.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
model=RandomForestRegressor(random_state=42)
model.fit(x_train,y_train)
explainer=shap.TreeExplainer(model)
shap_values=explainer.shap_values(x_test)
def test_top_features():
    mean_shap=pd.series(abs(shap_values).mean(axis=0),index=x.columns).sort_values(ascending=False)
    top_feature=mean_shap.index[0]
    print(f"Top feature identified by SHAP: {top_feature}")
    expected_top_features=['s5','bmi']
    assert top_feature in expected_top_features,f"Top Features should be "
    