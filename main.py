import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor

# 1. Load data
data = pd.read_csv("delivery_data.csv")
X = data[['distance', 'traffic']]
y = data['delivery_time']

# 2. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Start MLflow experiment
mlflow.set_experiment("delivery_time_prediction")

with mlflow.start_run():
    # 4. Train model
    model = RandomForestRegressor()
    model.fit(X_train, y_train)
    
    # 5. Predict & evaluate
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    
    # 6. Log parameters, metrics, and model
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_metric("mae", mae)
    mlflow.sklearn.log_model(model, "RandomForestRegressor")

    print(f"MAE: {mae}")
