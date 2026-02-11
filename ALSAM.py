import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
file_path="city_day.csv"
df=pd.read_csv(file_path)
df=df.replace(" ",np.nan)
df=df.replace("",np.nan)
num=df.select_dtypes(include=[np.number]).columns
cat=df.select_dtypes(include=["object"]).columns
df[num]=df[num].fillna(df[num].mean())
for c in cat:
  df[c]=df[c].fillna(df[c].mode()[0])
print("\n==== FIRST 5 ROWS(HEAD)=====\n")
print(df.head())
print("\n==== LAST 5 ROWS(TAIL)=====\n")
print(df.tail())
df["Date"]=pd.to_datetime(df["Date"])
print("\n========BASIC INFO========\n")
print(df.info())
df=pd.get_dummies(df,columns=["City"],drop_first=True)
x=df.drop(columns=["AQI","AQI_Bucket","Date"])
y=df["AQI"]
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
m=LinearRegression()
m.fit(x_train,y_train)
y_pred=m.predict(x_test)
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
rmse=np.sqrt(mse)
r2_score=r2_score(y_test,y_pred)
print("\n================")

print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("R2_SCORE:",r2_score)
print("================")
coef_df=pd.DataFrame(m.coef_,index=x.columns,columns=["Coefficient"])
print("\n================")
print(coef_df.head(15))
print("===============")
print(coef_df.tail(15))
print("================")
plt.figure(figsize=(10,5))
plt.scatter(y_test,y_pred)
plt.xlabel("Actual AQI")
plt.ylabel("Predicted AQI")
plt.title("Actual vs Predicted AQI")
plt.tight_layout()
plt.show()
plt.figure(figsize=(10,5))
plt.plot(range(len(y_test)),y_test,label="Actual AQI")
plt.plot(range(len(y_pred)),y_pred,label="Predicted AQI")
plt.xlabel("Data Points")
plt.ylabel("AQI")
plt.title("Actual vs Predicted AQI")
plt.legend()
plt.tight_layout()
plt.show()
print("\n==========PROGRAM SUCCESSFULLY")
