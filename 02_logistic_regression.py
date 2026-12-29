import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    'StudyHours': [1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7],
    'Pass': [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['StudyHours']]
y = df['Pass']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Results:", list(y_test))
print("Predicted Results:", list(y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict for a new student
new_student = pd.DataFrame({'StudyHours': [4]})
prediction = model.predict(new_student)

print("Result:", "Pass" if prediction[0] == 1 else "Fail")