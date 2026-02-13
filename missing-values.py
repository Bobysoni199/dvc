import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load data
data = pd.read_csv("delivery_data.csv")

# Fill missing feature values
data['distance'] = data['distance'].fillna(data['distance'].median())
data['traffic'] = data['traffic'].fillna(data['traffic'].median())

# Drop rows where target is missing
data = data.dropna(subset=['delivery_time'])

# Features and target
X = data[['distance', 'traffic']].copy()
y = data['delivery_time']

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, predictions)
print("MAE:", mae)
