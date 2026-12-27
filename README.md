# AI-Prac7
 Introduction to Machine Learning using Scikit-learn


# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


print("=========================")
print("MACHINE LEARNING USING SCIKIT-LEARN")
print("=========================")

#Step-1
data = {
    "Study_Hours":[1,2,3,4,5,6,7,8],
    "Marks":[35,56,45,23,56,45,56,66],

}
df = pd.DataFrame(data)
print("\nDataset")
print(df)

#Step-2
x = df[["Study_Hours"]]
y = df["Marks"]


#Step-3
x_train,x_test,y_train,y_test = train_test_split(
x,y,test_size=
0.25,
random_state=42
)

print("\nTraining Data size :",len(x_train))
print("\nTestinf Data size :",len(x_test))

#Step-4
model = LinearRegression()

#Step-5
model.fit(x_train,y_train)

#Step-6
predictions = model.predict(x_test)

print("\nActual Marks")
print(list(y_test))

print("\nPredicted Marks")
print(predictions)

#Step-7

mae = mean_absolute_error(y_test,predictions)
mse = mean_squared_error(y_test,predictions)

print("\nModel Evalution")
print("Mean Absolute Error :",round(mae,2))
print("Mean Squared Error :",round(mse,2))
