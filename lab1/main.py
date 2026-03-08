import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("japan_immigration_statistics_outbound.csv")

print("Первые 10 строк датасета:")
print(df.head(10))

print("\nИнформация о датасете:")
print(df.info())

missing_values = df.isnull().sum()

print("\nКоличество пропущенных значений по столбцам:")
print(missing_values[missing_values > 0])

numeric_columns = df.select_dtypes(include=[np.number]).columns
categorical_columns = df.select_dtypes(include=['object']).columns

for col in numeric_columns:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_columns:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nПроверка после заполнения:")
print(df.isnull().sum().sum())

scaler = MinMaxScaler()

df[numeric_columns] = scaler.fit_transform(df[numeric_columns])

print("\nНормализованные данные (первые 5 строк):")
print(df.head())

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

if len(categorical_columns) > 0:

    encoded = encoder.fit_transform(df[categorical_columns])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(categorical_columns)
    )

    df = df.drop(columns=categorical_columns)
    df = pd.concat([df, encoded_df], axis=1)

print("\nФинальный датасет:")
print(df.head())

print("\nРазмер датасета:")
print(df.shape)