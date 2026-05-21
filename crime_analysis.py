import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv("crime_data.csv")

# -------------------------------
# Preprocessing
# -------------------------------
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data = data.dropna()

data['Day'] = data['Date'].dt.date
crime_per_day = data.groupby('Day').size()

# -------------------------------
# ML MODEL (Prediction)
# -------------------------------
le = LabelEncoder()

data['Crime_Type_enc'] = le.fit_transform(data['Crime_Type'])
data['Location_enc'] = le.fit_transform(data['Location'])
data['Time_enc'] = le.fit_transform(data['Time'])
data['Severity_enc'] = le.fit_transform(data['Severity'])

X = data[['Crime_Type_enc', 'Location_enc', 'Time_enc']]
y = data['Severity_enc']

model = DecisionTreeClassifier()
model.fit(X, y)

# Example Prediction
sample = [[0, 0, 0]]  # example input
prediction = model.predict(sample)

print("\nPredicted Severity (encoded):", prediction[0])

# -------------------------------
# VISUALIZATION (ALL IN ONE)
# -------------------------------
plt.figure(figsize=(14,10))

plt.subplot(2,3,1)
plt.hist(crime_per_day, bins=5)
plt.title("Histogram")

plt.subplot(2,3,2)
data['Crime_Type'].value_counts().plot(kind='bar')
plt.title("Crime Type")

plt.subplot(2,3,3)
data['Severity'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title("Severity")

plt.subplot(2,3,4)
crime_per_day.plot()
plt.title("Trend")

plt.subplot(2,3,5)
pivot = pd.crosstab(data['Location'], data['Crime_Type'])
sns.heatmap(pivot, annot=True)
plt.title("Heatmap")

plt.tight_layout()
plt.show()

# -------------------------------
# Insights
# -------------------------------
print("\n----- Insights -----")
print("Most Common Crime:", data['Crime_Type'].mode()[0])
print("Most Dangerous Location:", data['Location'].mode()[0])