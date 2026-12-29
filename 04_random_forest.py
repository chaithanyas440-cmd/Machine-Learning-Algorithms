import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    'Age': [20, 25, 30, 35, 40, 45, 50, 55,
            22, 28, 33, 48, 52, 38, 26, 42],
    'Income': [15000, 25000, 30000, 40000, 50000, 60000,
               70000, 80000, 18000, 28000, 35000, 65000,
               75000, 45000, 22000, 55000],
    'TimeSpent': [10, 20, 25, 30, 40, 45, 50, 60,
                  15, 25, 35, 50, 55, 40, 20, 45],
    'Purchased': [0, 0, 0, 1, 1, 1, 1, 1,
                  0, 0, 1, 1, 1, 1, 0, 1]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['Age', 'Income', 'TimeSpent']]
y = df['Purchased']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Results:", list(y_test))
print("Predicted Results:", list(y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict for a new customer
new_customer = pd.DataFrame({
    'Age': [30],
    'Income': [35000],
    'TimeSpent': [35]
})

prediction = model.predict(new_customer)

print("Purchase Prediction:",
      "Will Purchase" if prediction[0] == 1 else "Will Not Purchase")