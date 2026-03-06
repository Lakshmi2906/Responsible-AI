from sklearn.tree import DecisionTreeClassifier,plot_tree
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
# load data
iris=load_iris()
x,y=iris.data,iris.target
clf=DecisionTreeClassifier(max_depth=3)
clf.fit(x,y)
plt.figure(figsize=(12,8))
plot_tree(clf,feature_names=iris.feature_names,class_names=iris.target_names,filled=True)
plt.show()

