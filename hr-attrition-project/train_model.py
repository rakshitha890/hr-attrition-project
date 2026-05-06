import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

print("Running training...")

# Load dataset
df = pd.read_csv("HR-Employee-Attrition.csv")

# Convert target
df['Attrition'] = df['Attrition'].map({'Yes':1, 'No':0})

X = df.drop('Attrition', axis=1)
y = df['Attrition']

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = RandomForestClassifier()
model.fit(X, y)

# Save
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model trained successfully!")