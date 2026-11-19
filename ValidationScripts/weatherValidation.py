import functions as func
from collections import Counter
import matplotlib.pyplot as plt

weatherHistory = []

func.initializeWeatherClimate('15301', '2024-01-01', '2025-01-01')
state = "Clear"
steps = 1000
temp = 25
for i in range(steps):
    state = func.nextWeatherState(state, temp)
    weatherHistory.append(state)
    

counts = Counter(weatherHistory)
labels = [str(v) for v in counts.keys()]

plt.bar(labels, counts.values())
plt.xlabel("Value")
plt.ylabel("Count")
plt.title("Counts of Unique Values")
plt.show()