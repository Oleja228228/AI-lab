import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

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

q1 = df['total'].quantile(0.25)
q3 = df['total'].quantile(0.75)

def classify(x):
    if x < q1:
        return 0
    elif x < q3:
        return 1
    else:
        return 2

df = df.copy()
df['total_class'] = df['total'].apply(classify)


X = df.drop(['total', 'total_class', 'year'], axis=1)
y = df['total_class']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy: ", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))