import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Load datasets from local folder
customer_path = "dataset/customer_data.csv"
payment_path = "dataset/payment_data.csv"

customer_df = pd.read_csv(customer_path)
payment_df = pd.read_csv(payment_path)

# Display first few rows
print("Customer Data:\n", customer_df.head())
print("\nPayment Data:\n", payment_df.head())

# Check for common column to merge
if 'id' in customer_df.columns and 'id' in payment_df.columns:
    merged_df = pd.merge(customer_df, payment_df, on='id', how='inner')
    print("\n Merged on 'id'")
else:
    merged_df = customer_df
    print("\n No common column to merge. Using customer_df only.")

# Check target column
target_column = 'label'  # You said it's a classification task
if target_column not in merged_df.columns:
    print(f"\n '{target_column}' column not found in dataset. Please verify column names.")
    print("Available columns:", merged_df.columns)
    exit()

# Drop unnecessary columns like 'id', 'update_date', 'report_date' etc.
drop_cols = ['id', 'update_date', 'report_date'] if set(['id', 'update_date', 'report_date']).issubset(merged_df.columns) else ['id']
merged_df = merged_df.drop(columns=drop_cols, errors='ignore')

# Handle missing values
merged_df = merged_df.fillna(0)

# Split features and target
X = merged_df.drop(columns=[target_column])
y = merged_df[target_column]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
