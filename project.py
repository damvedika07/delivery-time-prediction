import pandas as pd
from sklearn.linear_model import LinearRegression

# Load data
data = pd.read_csv("delivery_time_dataset.csv")

# Convert text to numbers
data['Traffic_Level'] = data['Traffic_Level'].map({'Low':0, 'Medium':1, 'High':2})
data['Time_of_Day'] = data['Time_of_Day'].map({'Morning':0, 'Afternoon':1, 'Evening':2, 'Night':3})
data['Weather'] = data['Weather'].map({'Clear':0, 'Foggy':1, 'Rainy':2})

# Input and output
X = data[['Distance_km','Traffic_Level','Time_of_Day','Weather']]
y = data['Delivery_Time_min']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict ONE value
sample = [[10, 2, 2, 2]]  # Distance, Traffic, Time, Weather
print("Predicted Delivery Time:", model.predict(sample)[0])