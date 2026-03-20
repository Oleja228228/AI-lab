import pandas as pd

df = pd.read_csv('clean_dataset.csv')

df = df.sort_values('year')

split_index = int(len(df) * 0.8)

train = df[:split_index]
test = df[split_index:]

X_train = train.drop(['Weight'], axis=1)
y_train = train['Weight']

X_test = test.drop(['Weight'], axis=1)
y_test = test['Weight']

