import pandas as pd
import numpy as numpy
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import acccuracy_score
from sklearn.metrics import acccuracy_score
from fairlearn.metrics import MetricFrame,selection_rate_difference
from fairlearn.preprocessing import CorrelationRemover
from diffprivlib.models import LogisticRegression as DPLoReg
import shap
np.random.seed(42)
n_samples=1000
gender=np.random.binomial(1,0.5,n_samples)
income=np.random.normal(50000,15000,n_samples)
income=income+(gender*10000)(
loan_approved=(income_np.random_normal))
