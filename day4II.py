import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
df=pd.read_csv('credit_data.csv')
protected_attribute='sex'
outcome='loan_status'
correlation=df.groupby([protected_attribute,'zip_code']).size().unstack(fill_value=0)
features=['age','income','zip_code']
x=df[features]
y=df[outcome]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.3,random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
test_results=pd.DataFrame({'actual':y_test,'predicted':y_pred,protected_attribute:x_test[protected_attribute]})
approval_rates=test_results.groupby(protected_attribute)['predicted'].mean()*100
def false_negative_rate(group):
    actual_pos=group['actual']==1
    pred_neg=group['predicted']==0
    fn=group[actual_pos & pred_neg].shape[0]
    total_actual_pos=group[actual_pos].shape[0]
    return (fn/total_actual_pos) if total_actual_pos>0 else 0
fnr_rates=test_results.groupby(protected_attribute).apply(false_negative_rate)*100
print(f"\nFalse Negative Rates(FNR: \n {fnr_rates})")
