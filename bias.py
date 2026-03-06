import pandas as pd
import numpy as np
data={'feature1':[1,np.nan,3],'feature2':['A','B','C']}
df=pd.DataFrame(data)
df['feature1']=df['feature1'].fillna(df['feature1'].mean())
print(df)