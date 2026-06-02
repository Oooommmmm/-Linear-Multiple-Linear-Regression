import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv('Housing.csv')

df.dropna(inplace=True) 

binary_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_columns:
    df[col] = df[col].map({'yes': 1, 'no': 0})

df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)

X_simple = df[['area']]
y = df['price']

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(X_simple, y, test_size=0.2, random_state=42)

simple_model = LinearRegression()
simple_model.fit(X_train_s, y_train_s)
y_pred_s = simple_model.predict(X_test_s)

print("Simple Linear Regression Results")
print(f"Intercept: {simple_model.intercept_:.2f}")
print(f"Coefficient for Area: {simple_model.coef_[0]:.4f}")
print(f"MAE: {mean_absolute_error(y_test_s, y_pred_s):.2f}")
print(f"MSE: {mean_squared_error(y_test_s, y_pred_s):.2f}")
print(f"R² Score: {r2_score(y_test_s, y_pred_s):.4f}\n")


features = ['area', 'bedrooms', 'bathrooms', 'airconditioning', 'furnishingstatus_semi-furnished', 'furnishingstatus_unfurnished']
X_multi = df[features]

X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y, test_size=0.2, random_state=42)

multi_model = LinearRegression()
multi_model.fit(X_train_m, y_train_m)
y_pred_m = multi_model.predict(X_test_m)

print("Multiple Linear Regression Results")
print(f"Intercept (Beta 0): {multi_model.intercept_:.2f}")
for feature, coef in zip(X_multi.columns, multi_model.coef_):
    print(f"Coefficient for {feature}: {coef:.2f}")

print(f"\nMAE: {mean_absolute_error(y_test_m, y_pred_m):.2f}")
print(f"MSE: {mean_squared_error(y_test_m, y_pred_m):.2f}")    
print(f"R² Score: {r2_score(y_test_m, y_pred_m):.4f}")

plt.figure(figsize=(8, 5))
plt.scatter(X_test_s, y_test_s, color='blue', alpha=0.5, label='Actual Prices')
plt.plot(X_test_s, y_pred_s, color='red', linewidth=2, label='Regression Line')
plt.title('House Area vs Price (Test Set)')
plt.xlabel('Area (sq ft)')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.show()