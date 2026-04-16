# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# import seaborn as sns

# from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
# from sklearn.preprocessing import LabelEncoder, StandardScaler
# from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# from sklearn.linear_model import LogisticRegression
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.ensemble import RandomForestClassifier

# from xgboost import XGBClassifier
# from imblearn.over_sampling import SMOTE

# import tensorflow as tf


# # Load dataset
# df = pd.read_csv("US_Accidents_March23.csv", nrows=100000)

# df = df[['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Weather_Condition', 'Severity']]
# df = df.dropna()

# df.head()
# y = y - 1

# # Encode categorical variable
# le = LabelEncoder()
# df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'])

# X = df.drop('Severity', axis=1)
# y = df['Severity']

# scaler = StandardScaler()
# X = scaler.fit_transform(X)

# # Handle class imbalance
# sm = SMOTE()
# X, y = sm.fit_resample(X, y)

# # Split data
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# # Train and evaluate models
# models = {
#     "Logistic Regression": LogisticRegression(max_iter=200),
#     "Decision Tree": DecisionTreeClassifier(),
#     "Random Forest": RandomForestClassifier(),
#     "XGBoost": XGBClassifier()
# }

# results = {}

# for name, model in models.items():
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     acc = accuracy_score(y_test, y_pred)
#     results[name] = acc
#     print(f"{name}: {acc}")

# # Visualize results
# plt.figure()
# plt.bar(results.keys(), results.values())
# plt.title("Model Comparison")
# plt.xlabel("Models")
# plt.ylabel("Accuracy")
# plt.xticks(rotation=30)
# plt.show()



# # hyperparameter tuning for Random Forest
# param_grid = {
#     'n_estimators': [50, 100],
#     'max_depth': [5, 10, None]
# }

# grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
# grid.fit(X_train, y_train)

# best_model = grid.best_estimator_

# print("Best Parameters:", grid.best_params_)

# # Evaluate best model
# y_pred = best_model.predict(X_test)

# print("Accuracy:", accuracy_score(y_test, y_pred))

# cm = confusion_matrix(y_test, y_pred)

# plt.figure()
# sns.heatmap(cm, annot=True, fmt='d')
# plt.title("Confusion Matrix")
# plt.show()

# print(classification_report(y_test, y_pred))

# # feature importance

# importances = best_model.feature_importances_
# features = ['Temp', 'Humidity', 'Visibility', 'Weather']

# plt.figure()
# plt.barh(features, importances)
# plt.title("Feature Importance")
# plt.show()


# # cross validation
# scores = cross_val_score(best_model, X, y, cv=5)
# print("Cross-validation accuracy:", scores.mean())


# # model
# model = tf.keras.Sequential([
#     tf.keras.layers.Dense(128, activation='relu'),
#     tf.keras.layers.BatchNormalization(),
#     tf.keras.layers.Dropout(0.3),
#     tf.keras.layers.Dense(64, activation='relu'),
#     tf.keras.layers.Dense(4, activation='softmax')
# ])

# model.compile(optimizer='adam',
#               loss='sparse_categorical_crossentropy',
#               metrics=['accuracy'])

# history = model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# #  DL graphs
# plt.figure()
# plt.plot(history.history['accuracy'])
# plt.plot(history.history['val_accuracy'])
# plt.title("Deep Learning Accuracy")
# plt.xlabel("Epoch")
# plt.ylabel("Accuracy")
# plt.legend(["Train", "Validation"])
# plt.show()


# # loss graph

# plt.figure()
# plt.plot(history.history['loss'])
# plt.plot(history.history['val_loss'])
# plt.title("Deep Learning Loss")
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.legend(["Train", "Validation"])
# plt.show()


# # best model evaluation

# import pickle
# pickle.dump(best_model, open('model.pkl', 'wb'))




# ==============================
# 🚦 TRAFFIC ACCIDENT SEVERITY PREDICTION
# FULL MLDL PIPELINE
# ==============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

import tensorflow as tf
import pickle

# ==============================
# 📊 LOAD DATA
# ==============================

print("\n📂 Loading Dataset...\n")

df = pd.read_csv("US_Accidents_March23.csv", nrows=100000)

df = df[['Temperature(F)', 'Humidity(%)', 'Visibility(mi)', 'Weather_Condition', 'Severity']]
df = df.dropna()

print("=== SAMPLE DATA ===")
print(df.head(5).to_string())

# ==============================
# 🧹 DATA PREPROCESSING
# ==============================

le = LabelEncoder()
df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'])

X = df.drop('Severity', axis=1)
y = df['Severity']

# FIX FOR XGBOOST
y = y - 1

scaler = StandardScaler()
X = scaler.fit_transform(X)

# ==============================
# ⚖️ HANDLE IMBALANCE (SMOTE)
# ==============================

print("\n⚖️ Applying SMOTE...\n")
sm = SMOTE()
X, y = sm.fit_resample(X, y)

# ==============================
# ✂️ SPLIT DATA
# ==============================

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# ==============================
# 🤖 MULTIPLE ML MODELS
# ==============================

print("\n🤖 Training Models...\n")

models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric='mlogloss')
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred_temp = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred_temp)
    results[name] = acc
    print(f"{name}: {acc:.4f}")

# ==============================
# 📊 MODEL COMPARISON GRAPH
# ==============================

plt.figure()
plt.bar(results.keys(), results.values())
plt.title("Model Comparison (Accuracy)")
plt.xlabel("Models")
plt.ylabel("Accuracy")
plt.xticks(rotation=30)
plt.grid()
plt.show()

# ==============================
# ⚙️ HYPERPARAMETER TUNING
# ==============================

print("\n⚙️ Hyperparameter Tuning (Random Forest)...\n")

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [5, 10, None]
}

grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)

# ==============================
# 📊 FINAL EVALUATION
# ==============================

y_pred = best_model.predict(X_test)

print("\n=== FINAL MODEL PERFORMANCE ===")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ==============================
# 📈 FEATURE IMPORTANCE
# ==============================

importances = best_model.feature_importances_
features = ['Temperature', 'Humidity', 'Visibility', 'Weather']

plt.figure()
plt.barh(features, importances)
plt.title("Feature Importance")
plt.xlabel("Importance Score")
plt.show()

# ==============================
# 🔁 CROSS VALIDATION
# ==============================

scores = cross_val_score(best_model, X, y, cv=5)
print("\nCross-validation accuracy:", scores.mean())

# ==============================
# 🤖 DEEP LEARNING MODEL
# ==============================

print("\n🤖 Training Deep Learning Model...\n")

dl_model = tf.keras.Sequential([
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(4, activation='softmax')
])

dl_model.compile(optimizer='adam',
                 loss='sparse_categorical_crossentropy',
                 metrics=['accuracy'])

history = dl_model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# ==============================
# 📊 DL GRAPHS
# ==============================

# Accuracy
plt.figure()
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Deep Learning Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

# Loss
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Deep Learning Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.show()

# ==============================
# 💾 SAVE MODEL
# ==============================

pickle.dump(best_model, open('model.pkl', 'wb'))

print("\n✅ Model saved successfully as model.pkl")


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Creating a sample dataset
X, y = make_classification(n_samples=500, n_features=10, n_informative=8, n_classes=2)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

# Neural Network Structure
input_size = X.shape[1]
hidden_size = 5
output_size = 1

# Helper functions for the Neural Network
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def forward_pass(X, weights1, weights2):
    hidden_input = np.dot(X, weights1)
    hidden_output = sigmoid(hidden_input)
    output_input = np.dot(hidden_output, weights2)
    output = sigmoid(output_input)
    return output

def compute_fitness(weights):
    predictions = forward_pass(X_train, weights['w1'], weights['w2'])
    predictions = (predictions > 0.5).astype(int)
    accuracy = accuracy_score(y_train, predictions)
    return accuracy

# Genetic Algorithm Parameters
population_size = 20
generations = 50
mutation_rate = 0.1

# Initialize Population
population = []
for _ in range(population_size):
    individual = {
        'w1': np.random.randn(input_size, hidden_size),
        'w2': np.random.randn(hidden_size, output_size)
    }
    population.append(individual)

# Tracking performance
best_fitness_history = []
average_fitness_history = []

# Main Genetic Algorithm Loop
for generation in range(generations):
    # Evaluate Fitness of each Individual
    fitness_scores = np.array([compute_fitness(individual) for individual in population])
    best_fitness = np.max(fitness_scores)
    average_fitness = np.mean(fitness_scores)
    best_fitness_history.append(best_fitness)
    average_fitness_history.append(average_fitness)
    
    # Selection: Select top half of the population
    sorted_indices = np.argsort(fitness_scores)[::-1]
    population = [population[i] for i in sorted_indices[:population_size//2]]
    # Crossover and Mutation
    new_population = []
    while len(new_population) < population_size:
        parents = np.random.choice(population, 2, replace=False)
        child = {
            'w1': (parents[0]['w1'] + parents[1]['w1']) / 2,
            'w2': (parents[0]['w2'] + parents[1]['w2']) / 2
        }
        
        # Mutation
        if np.random.rand() < mutation_rate:
            child['w1'] += np.random.randn(*child['w1'].shape) * 0.1
            child['w2'] += np.random.randn(*child['w2'].shape) * 0.1
        
        new_population.append(child)
    population = new_population
    
    print(f"Generation {generation+1}, Best Fitness: {best_fitness:.4f}")

# Evaluate the best individual on validation set
best_individual = population[np.argmax(fitness_scores)]
predictions = forward_pass(X_val, best_individual['w1'], best_individual['w2'])
predictions = (predictions > 0.5).astype(int)
final_accuracy = accuracy_score(y_val, predictions)
print(f"Final Accuracy on Validation Set: {final_accuracy:.4f}")

# Plotting the results
plt.figure(figsize=(10, 5))
plt.plot(best_fitness_history, label='Best Fitness')
plt.plot(average_fitness_history, label='Average Fitness')
plt.title('Fitness Over Generations')
plt.xlabel('Generation')
plt.ylabel('Fitness')
plt.legend()
plt.grid(True)
plt.show()
