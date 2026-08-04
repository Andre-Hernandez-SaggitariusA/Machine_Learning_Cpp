import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

df = pd.read_csv("results.csv")

x = df["x"].to_numpy()
expected = df["expected"].to_numpy()
predicted = df["generated"].to_numpy()

plt.plot(x, expected, linestyle="--")
plt.plot(x, predicted)
plt.axvline(x=30*0.05, color="red", linestyle="--")
plt.grid(True)
plt.show()
