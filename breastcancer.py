# import shap
# import pandas as pd
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.datasets import load_breast_cancer
# data=load_breast_cancer()
# X=pd.DataFrame(data.data,columns=data.feature_names)
# y=pd.Series(data.target)
# X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
# clf=RandomForestClassifier(random)

import shap
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
data = load_breast_cancer()
x = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)
clf = RandomForestClassifier(random_state=42)
clf.fit(x_train, y_train)
explainer = shap.Explainer(clf, x_train)
shap_values = explainer(x_test)
shap.plots.bar(shap_values[:,:,1])
plt.show()