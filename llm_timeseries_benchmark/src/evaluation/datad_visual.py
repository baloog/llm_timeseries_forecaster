import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('data/processed/csv/classification_dataset.csv')

sample = df.iloc[0].values[:-1]  # remove label if present

plt.plot(sample)
plt.title("One Time-Series Sample")
plt.show()