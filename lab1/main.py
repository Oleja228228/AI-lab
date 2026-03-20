import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("japan_immigration_statistics_outbound.csv")

df.to_csv("raw_dataset.csv", index=False)

print("Первые 10 строк датасета:")
print(df.head(10))

print("\nИнформация о датасете:")
print(df.info())

print("\nКоличество пропущенных значений по столбцам:")
missing = df.isnull().sum()
print(missing[missing > 0])

numeric_columns = df.select_dtypes(include=[np.number]).columns
categorical_columns = df.select_dtypes(include=['object']).columns

df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nКоличество пропусков после заполнения:")
print(df.isnull().sum().sum())

scaler = MinMaxScaler()
df_scaled_demo = df.copy()
df_scaled_demo[numeric_columns] = scaler.fit_transform(df_scaled_demo[numeric_columns])

print("\nПример нормализации (не используется дальше):")
print(df_scaled_demo.head())

if len(categorical_columns) > 0:
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    encoded = encoder.fit_transform(df[categorical_columns])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(categorical_columns)
    )

    df = df.drop(columns=categorical_columns)
    df = pd.concat([df, encoded_df], axis=1)

df.to_csv("clean_dataset.csv", index=False)

print("\nФинальный датасет (для следующей лабы):")
print(df.head())

print("\nРазмер датасета:")
print(df.shape)