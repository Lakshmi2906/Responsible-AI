import pandas as pd 
import numpy as np
data={
    'userID':[1,2,3,4,5,6],
    'Name':['Alice','Suba','Usha','Gayu','Sai','Deva'],
    'Age':[25,34,56,67,89,90],
    'Email':['alice@gmail.com','suba@gmail.com','usha@gmail.com','Gayu@gmail.com','sai@gmail.com','deva@gmail.com'],
    'PurchaseHistory':[150.00,45.50,0.00,1200.00,214.40,230.00],
    'Location':['NY','CA','TX','NY','GT','YU'],
    'IPAddress':['192.168.1.1','10.0.0.1','10.0.0.2','10.0.0.3','10.0.0.4','10.0.0.5']
}
df_raw=pd.DataFrame(data)
print("Original DataFrame: ")
print(df_raw)