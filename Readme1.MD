# Flight Price Prediction using Batch Gradient Descent

## Overview
This repository contains Python implementations for predicting flight ticket prices using **Batch Gradient Descent (BGD)** and feature engineering techniques. The models are trained on historical flight data and predict ticket prices for unseen test data.

Two scripts are included:

1. **Train-Test Split Version**: Uses `train_test_split` to evaluate the model performance (R² score reported).  
2. **Full Test Prediction Version**: Trains on the entire dataset and predicts prices for an independent test dataset.

Both versions apply **log transformation** on the target (`Price`) to reduce skewness and improve model convergence.

---

## Dataset
- `Data_Train.xlsx`: Contains flight information along with target `Price`.  
- `Test_set.xlsx`: Contains flight information without target price, used for final prediction.

### Columns:
- Airline  
- Source  
- Destination  
- Route  
- Date_of_Journey  
- Dep_Time  
- Arrival_Time  
- Duration  
- Total_Stops  
- Additional_Info  
- Price (only in train dataset)  

---

## Preprocessing / Feature Engineering

1. **Missing Values Handling**  
   - Filled using the most frequent value in each column.

2. **Date and Time Features**  
   - `Date_of_Journey` → day, month, year, weekend  
   - `Dep_Time` → departure hour and minute  
   - `Arrival_Time` → arrival hour and minute  
   - `Duration` → converted into total minutes

3. **Categorical Encoding**  
   - Airline, Source, Destination → One-Hot Encoding  
   - For test data, the same encoder fitted on training data is used to avoid column mismatch.

4. **Log Transformation**  
   - `Price` is log-transformed to reduce skewness and stabilize variance.

---

## Model

**Batch Gradient Descent (BGD) Linear Regression**

- **Learning rate (`lr`)**: 0.001  
- **Epochs**: 20,000  
- **Weight initialization**: zeros  
- **Target**: log(Price)  
- **Prediction**: returns log(Price), which is inverse-transformed to original scale.

**Gradient Update Formula**:

- Intercept update:
b = b - lr * (-2 * mean(y_true - y_pred))

- Coefficient update:


m = m - lr * (-2 * (y_true - y_pred).dot(X)/n_samples)


---

## Scaling
- Features and target are **standardized** using `StandardScaler` to improve gradient descent convergence.  
- After prediction, target is inverse-transformed back to original scale (or can apply `np.exp()` if log-transform applied).

---

## Usage

### Train-Test Split Version
```python
# Load data
df = pd.read_excel("Data_Train.xlsx")

# Feature Engineering
f = Feature_engineering(df)
df_processed = f.get_processed_data()

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    df_processed.drop("Price", axis=1),
    df_processed["Price"],
    test_size=0.2,
    random_state=42
)

# Scaling
scaler_x = StandardScaler()
x_train_scaled = scaler_x.fit_transform(x_train)
x_test_scaled = scaler_x.transform(x_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1,1))
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1,1))

# Train BGD model
model = sdg(lr=0.001, epochs=20000)
model.fit(x_train_scaled, y_train_scaled)

# Predict
y_pred = model.predict(x_test_scaled)


Full Test Prediction Version

# Train on full data
f_train = Feature_engineering(df_train, is_train=True)
df_train_processed = f_train.get_processed_data()

x_train = df_train_processed.drop("Price", axis=1)
y_train = df_train_processed["Price"].values.reshape(-1,1)

# Scaling
scaler_x = StandardScaler()
x_train_scaled = scaler_x.fit_transform(x_train)
scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train).ravel()

# Train model
model = sdg(lr=0.001, epochs=20000)
model.fit(x_train_scaled, y_train_scaled)

# Load test data and transform
df_test = pd.read_excel("Test_set.xlsx")
f_test = Feature_engineering(df_test, encoder=f_train.encoder, is_train=False)
x_test_processed = f_test.get_processed_data()
x_test_scaled = scaler_x.transform(x_test_processed)

# Predict
y_pred_scaled = model.predict(x_test_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1,1)).ravel()

erformance

Using train-test split, the R² score of the model is around 71%.

Log transformation on target improves performance and reduces skewness.

Notes

Batch Gradient Descent may be slower for large datasets.

Scaling features is essential for proper convergence.

Ensure test data has same columns as training data for prediction.

#author- Karan Shakya