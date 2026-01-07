import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = pd.read_csv("Housing.csv")   # use your exact CSV file name

# Show columns
print("Columns:\n", data.columns)

# Convert yes/no to 1/0
yes_no_cols = [
    'mainroad', 'guestroom', 'basement',
    'hotwaterheating', 'airconditioning', 'prefarea'
]

for col in yes_no_cols:
    data[col] = data[col].map({'yes': 1, 'no': 0})

# One-hot encode furnishing status
data = pd.get_dummies(data, columns=['furnishingstatus'], drop_first=True)

# Split features and target
X = data.drop('price', axis=1)
y = data['price']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nRMSE:", rmse)
print("R2 Score:", r2)

# Example prediction
example_price = model.predict(X_test[0].reshape(1, -1))
print("Predicted House Price:", example_price[0])