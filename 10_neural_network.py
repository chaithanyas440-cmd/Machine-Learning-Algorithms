import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Load handwritten digit dataset
digits = load_digits()

X = digits.data / 16.0
y = digits.target

# Display sample image
plt.imshow(digits.images[0], cmap='gray')
plt.title("Digit: " + str(y[0]))
plt.axis('off')
plt.show()

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Neural Network model
model = MLPClassifier(
    hidden_layer_sizes=(64,),
    activation='relu',
    max_iter=500,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Digits:", y_test[:10])
print("Predicted Digits:", y_pred[:10])
print("Accuracy:", accuracy_score(y_test, y_pred))