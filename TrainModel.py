import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv("US_Accidents_March23.csv", nrows=100000)

df = df[['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Weather_Condition', 'Severity']]
df = df.dropna()

# Encode
le = LabelEncoder()
df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'])

X = df.drop('Severity', axis=1)
y = df['Severity']

# Train
model = RandomForestClassifier()
model.fit(X, y)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model trained and saved!")