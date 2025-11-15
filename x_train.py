import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
data = pd.read_csv(r"D:\universty\second years\sem two\data mining\New folder/clv_data.csv")
print(type(data))
print(data.head())
print(data.describe())
print(data.shape)
print(data.dtypes)
print(data.tail())
print(data.info())
print(data.isnull().sum())
print(data.duplicated().sum())
data = data.drop_duplicates()
print(data.duplicated().sum())
s = SimpleImputer(missing_values=np.nan, strategy="most_frequent")
s.fit(data[['age', 'days_on_platform', 'gender']])
print(s.statistics_)
data[['age', 'days_on_platform', 'gender']] = s.transform(data[['age', 'days_on_platform', 'gender']])
print(data.isnull().sum())

s = LabelEncoder()
s.fit(data['gender'])
print(s.classes_)
data['gender'] = s.transform(data['gender'])

s.fit(data['city'])
print(s.classes_)
data['city'] = s.transform(data['city'])

x = data.iloc[:, :-1].values
y = data.iloc[:, :-1].values
print("#############################")

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)
print(x_train)

