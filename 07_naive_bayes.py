from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Create message dataset
messages = [
    "Win a free mobile phone now",
    "Congratulations you won a lottery",
    "Claim your free prize today",
    "You have won free cash",
    "Click here to get a free gift",
    "Limited offer win money now",
    "Are you coming to college",
    "Please submit your assignment",
    "Let's meet tomorrow",
    "Your class starts at 9 AM",
    "Please call me later",
    "Have you completed your homework",
    "The meeting is scheduled today",
    "I will send the notes",
    "Thank you for your help",
    "See you at college tomorrow"
]

# 1 = Spam, 0 = Not Spam
labels = [
    1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0,
    0, 0, 0, 0
]

# Convert text into numerical data
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(messages)

y = labels

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Create Naive Bayes model
model = MultinomialNB()

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Actual Results:", y_test)
print("Predicted Results:", y_pred)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test a new message
new_message = ["Congratulations you won a free prize"]

new_message_vector = vectorizer.transform(new_message)
prediction = model.predict(new_message_vector)

print("Message Status:",
      "Spam" if prediction[0] == 1 else "Not Spam")