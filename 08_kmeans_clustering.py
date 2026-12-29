import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Create customer dataset
data = {
    'AnnualIncome': [15, 18, 20, 22, 25, 30, 35, 40,
                     60, 65, 70, 75, 80, 85, 90],
    'SpendingScore': [80, 85, 75, 90, 70, 65, 60, 55,
                      40, 35, 30, 25, 20, 15, 10]
}

df = pd.DataFrame(data)

# Select input features
X = df[['AnnualIncome', 'SpendingScore']]

# Scale the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create K-Means model
model = KMeans(n_clusters=3, random_state=42, n_init=10)

# Train the model and assign clusters
df['Cluster'] = model.fit_predict(X_scaled)

# Display customer clusters
print("Customer Segmentation:")
print(df)

# Visualize the clusters
plt.scatter(
    df['AnnualIncome'],
    df['SpendingScore'],
    c=df['Cluster']
)

plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.show()