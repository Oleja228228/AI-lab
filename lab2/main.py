import pandas as pd
from sklearn.linear_model import LinearRegression

df = pd.read_csv('clean_dataset.csv')

df = df.sort_values('year')

split_index = int(len(df) * 0.8)

train = df[:split_index]
test = df[split_index:]

X_train = train.drop(['Weight'], axis=1)
y_train = train['Weight']

X_test = test.drop(['Weight'], axis=1)
y_test = test['Weight']

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)

y_pred_test = linear_model.predict(X_test)

