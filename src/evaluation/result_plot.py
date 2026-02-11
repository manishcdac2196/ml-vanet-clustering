import matplotlib.pyplot as plt

labels = ["Rule-Based", "ML-Based"]
values = [109, 105]

plt.bar(labels, values)
plt.title("Reclustering Events Comparison")
plt.ylabel("Number of Events")
plt.show()
