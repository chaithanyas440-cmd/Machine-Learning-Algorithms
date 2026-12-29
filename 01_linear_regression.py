import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Create dataset
data = {
    'Area': [500, 600, 700, 800, 900, 1000, 1100, 1200],
    'Price': [20, 24, 28, 32, 36, 40, 44, 48]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['Area']]
y = df['Price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Prices:", list(y_test))
print("Predicted Prices:", y_pred)
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

# Predict new house price
new_house = pd.DataFrame({'Area': [1500]})
print("Predicted Price:", model.predict(new_house))