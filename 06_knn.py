import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# Create dataset
data = {
    'StudyHours': [1, 2, 3, 4, 5, 6, 7, 8,
                   2, 3, 4, 5, 6, 7, 8, 9],
    'Attendance': [40, 45, 50, 55, 65, 70, 80, 90,
                   50, 55, 60, 65, 75, 85, 90, 95],
    'Performance': [0, 0, 0, 0, 1, 1, 1, 1,
                    0, 0, 0, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

# Separate input and output
X = df[['StudyHours', 'Attendance']]
y = df['Performance']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Create KNN model
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Results:", list(y_test))
print("Predicted Results:", list(y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

# Predict for a new student
new_student = pd.DataFrame({
    'StudyHours': [6],
    'Attendance': [80]
})

prediction = model.predict(new_student)

print("Student Performance:",
      "Good" if prediction[0] == 1 else "Needs Improvement")