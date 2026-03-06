import pandas as pd
from aif360.datasets import StandardDataset
from aif360.metrics import BinaryLabelDatasetMetric
dataset=StandardDataset(df=pd.read_csv('adult.csv'),label_name='income',favorable_classes=['>50K,>50k'],protected_attribute_names=['sex'],privileged_classes=[[,male]])