import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
import json

# Load the data
print("Loading data from Mech-ML.csv...")
df = pd.read_csv('Mech ML.csv')

# Display the data
print("\n📊 Dataset:")
print(df)
print(f"\nTotal data points: {len(df)}")

# Extract features and target
X = df['Cycles'].values.reshape(-1, 1)
y = df['Alternating Stress (MPa)'].values

# Apply log transformation (common for S-N curves in fatigue analysis)
print("\n🔄 Applying log-log transformation...")
X_log = np.log10(X)
y_log = np.log10(y)

# Try different polynomial degrees and select the best
best_degree = 1
best_r2 = 0
best_model = None
best_poly = None

print("\n🧪 Testing different polynomial degrees...")
for degree in range(1, 4):
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X_log)
    
    model = LinearRegression()
    model.fit(X_poly, y_log)
    
    y_pred_log = model.predict(X_poly)
    r2 = r2_score(y_log, y_pred_log)
    
    print(f"  Degree {degree}: R² = {r2:.6f}")
    
    if r2 > best_r2:
        best_r2 = r2
        best_degree = degree
        best_model = model
        best_poly = poly

print(f"\n✅ Best model: Polynomial degree {best_degree} with R² = {best_r2:.6f}")

# Make predictions with the best model
X_poly_best = best_poly.fit_transform(X_log)
y_pred_log = best_model.predict(X_poly_best)
y_pred = 10 ** y_pred_log

# Calculate metrics
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)

print(f"\n📈 Model Performance:")
print(f"  R² Score: {best_r2:.6f}")
print(f"  RMSE: {rmse:.2f} MPa")

# Prepare coefficients for export
coefficients = {
    "degree": best_degree,
    "intercept": float(best_model.intercept_),
    "coefficients": [float(coef) for coef in best_model.coef_],
    "r2_score": float(best_r2),
    "rmse": float(rmse),
    "model_type": "log-log polynomial regression"
}

# Save to JSON
with open('model_coefficients.json', 'w') as f:
    json.dump(coefficients, f, indent=2)

print("\n💾 Model coefficients saved to 'model_coefficients.json'")

# Show prediction examples
print("\n🔮 Sample Predictions:")
test_cycles = [10, 100, 1000, 10000, 100000, 1000000]
for cycle in test_cycles:
    cycle_log = np.log10(cycle)
    X_test_poly = best_poly.transform([[cycle_log]])
    stress_log_pred = best_model.predict(X_test_poly)[0]
    stress_pred = 10 ** stress_log_pred
    
    # Find actual value if exists
    actual = df[df['Cycles'] == cycle]['Alternating Stress (MPa)'].values
    if len(actual) > 0:
        print(f"  Cycles: {cycle:>8} | Predicted: {stress_pred:>8.2f} MPa | Actual: {actual[0]:>8.2f} MPa")
    else:
        print(f"  Cycles: {cycle:>8} | Predicted: {stress_pred:>8.2f} MPa")

print("\n✨ Training complete! You can now use index.html for predictions.")
