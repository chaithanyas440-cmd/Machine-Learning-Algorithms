import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

# Create dataset
data = {
    'Area': [500, 600, 700, 800, 900, 1000, 1100, 1200,
             1300, 1400, 1500, 1600],
    'Price': [20, 24, 28, 32, 36, 40, 44, 48,
              52, 56, 60, 64]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['Area']]
y = df['Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create model
model = GradientBoostingRegressor(n_estimators=100, random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Prices:", list(y_test))
print("Predicted Prices:", y_pred)
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))