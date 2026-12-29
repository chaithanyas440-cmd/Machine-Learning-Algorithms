import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    'Income': [25000, 30000, 40000, 50000, 60000,
               70000, 80000, 35000, 45000, 90000],
    'CreditScore': [500, 550, 600, 650, 700,
                    750, 800, 580, 620, 850],
    'LoanAmount': [500000, 400000, 300000, 350000, 400000,
                   300000, 500000, 450000, 250000, 400000],
    'Approved': [0, 0, 1, 1, 1, 1, 1, 0, 1, 1]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['Income', 'CreditScore', 'LoanAmount']]
y = df['Approved']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = DecisionTreeClassifier(random_state=42)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Results:", list(y_test))
print("Predicted Results:", list(y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict new loan application
new_person = [[60000, 720, 350000]]
prediction = model.predict(new_person)

print("Loan Status:", "Approved" if prediction[0] == 1 else "Rejected")