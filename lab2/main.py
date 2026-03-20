import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import mean_absolute_error

df = pd.read_csv('clean_dataset.csv')

df = df.sort_values('year')

split_index = int(len(df) * 0.8)

train = df[:split_index]
test = df[split_index:]

X_train = train.drop(['total'], axis=1)
y_train = train['total']

X_test = test.drop(['total'], axis=1)
y_test = test['total']

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

y_pred_test = linear_model.predict(X_test)

MSE = mean_squared_error(y_test, y_pred_test)
RMSE = root_mean_squared_error(y_test, y_pred_test)
MAE = mean_absolute_error(y_test, y_pred_test)

print(df['total'].describe())
print("MSE: ", MSE)
print("RMSE: ", RMSE)
print("MAE: ", MAE)