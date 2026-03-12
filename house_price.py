import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# 1. Prepare the data
data = {
    "Area": [800, 1000, 1200, 1500, 1800, 2000, 2200, 2500],
    "Price": [20000, 25000, 30000, 35000, 40000, 45000, 50000, 55000]
}

df = pd.DataFrame(data)

# 2. Split into Input (X) and Output (y)
X = df[["Area"]]
y = df["Price"]

# 3. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Initialize and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Make a prediction for a 1400 sq ft house
area_to_predict = [[1400]]
predicted_price = model.predict(area_to_predict)

# 6. Print Results
print("--- House Price Prediction Model ---")
print(f"Predicted price for 1400 sq ft: {predicted_price[0]:.2f}")
print("\nPredictions for other areas:")
test_list = [1000, 1600, 2000, 2400]
for a in test_list:
    p = model.predict([[a]])[0]
    print(f"Area: {a} -> Predicted Price: {p:.2f}")

# 7. Create the Visualization (Graph)
plt.scatter(df["Area"], df["Price"], color="blue", label="Actual Data")
plt.plot(df["Area"], model.predict(X), color="red", label="Regression Line")
plt.scatter(1400, predicted_price[0], color="green", marker="*", s=200, label="Our Prediction")
plt.xlabel("Area (sq ft)")
plt.ylabel("Price")
plt.title("House Price Prediction")
plt.legend()
plt.show()