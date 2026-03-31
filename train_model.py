import pandas as pd
import numpy as np
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("Loading data...")
df = pd.read_csv("loan_data.csv")
print(f"Dataset shape: {df.shape}")

df = df.dropna()
print(f"After dropping NaN: {df.shape}")

df = df[df['person_age'] <= 100]
df = df[df['person_emp_exp'] <= 60]
print(f"After removing outliers: {df.shape}")

categorical_cols = ['person_gender', 'person_education', 'person_home_ownership',
                    'loan_intent', 'previous_loan_defaults_on_file']
numerical_cols = ['person_age', 'person_income', 'person_emp_exp', 'loan_amnt',
                  'loan_int_rate', 'loan_percent_income', 'cb_person_cred_hist_length',
                  'credit_score']

label_encoders = {}
encoding_maps = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le
    encoding_maps[col] = {str(label): int(code) for label, code in zip(le.classes_, range(len(le.classes_)))}
    print(f"  {col}: {encoding_maps[col]}")

feature_cols = numerical_cols + categorical_cols
X = df[feature_cols].values
y = df['loan_status'].values

scaler = StandardScaler()
X[:, :len(numerical_cols)] = scaler.fit_transform(X[:, :len(numerical_cols)])

scaler_params = {
    'mean': scaler.mean_.tolist(),
    'scale': scaler.scale_.tolist()
}

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTraining set: {X_train.shape[0]} samples")
print(f"Test set:     {X_test.shape[0]} samples")
print(f"Class distribution - Train: {dict(zip(*np.unique(y_train, return_counts=True)))}")
print(f"Class distribution - Test:  {dict(zip(*np.unique(y_test, return_counts=True)))}")

print("\nTraining Random Forest Classifier...")
rf = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
y_proba = rf.predict_proba(X_test)[:, 1]
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'='*50}")
print(f"Random Forest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"{'='*50}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Safe (Approved)', 'Risky (Default)']))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nTop Feature Importances:")
importances = rf.feature_importances_
for name, imp in sorted(zip(feature_cols, importances), key=lambda x: -x[1]):
    print(f"  {name:35s} {imp:.4f}")

def export_tree(tree, tree_idx):
    t = tree.tree_
    
    def recurse(node_id):
        if t.children_left[node_id] == -1:
            values = t.value[node_id][0]
            total = values.sum()
            return {
                'type': 'leaf',
                'prob': float(values[1] / total) if total > 0 else 0.0
            }
        else:
            return {
                'type': 'split',
                'feature': int(t.feature[node_id]),
                'threshold': float(t.threshold[node_id]),
                'left': recurse(int(t.children_left[node_id])),
                'right': recurse(int(t.children_right[node_id]))
            }
    
    return recurse(0)

print("\nExporting model to JSON...")
trees_json = []
for i, tree in enumerate(rf.estimators_):
    trees_json.append(export_tree(tree, i))
    if (i + 1) % 20 == 0:
        print(f"  Exported {i+1}/{len(rf.estimators_)} trees")

model_data = {
    'model_type': 'random_forest',
    'n_estimators': len(rf.estimators_),
    'accuracy': float(accuracy),
    'feature_names': feature_cols,
    'numerical_cols': numerical_cols,
    'categorical_cols': categorical_cols,
    'encoding_maps': encoding_maps,
    'scaler': scaler_params,
    'trees': trees_json
}

with open('model_params.json', 'w') as f:
    json.dump(model_data, f)

file_size_mb = len(json.dumps(model_data)) / (1024 * 1024)
print(f"\nmodel_params.json saved! (Size: {file_size_mb:.2f} MB)")
print(f"Contains {len(trees_json)} decision trees")
print("\nDone! You can now open index.html in your browser.")
