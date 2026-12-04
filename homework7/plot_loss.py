import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("out/loss_history.csv")
plt.plot(df["epoch"], df["loss"])
plt.xlabel("Epoch"); plt.ylabel("MSE loss"); plt.title("Training loss")
plt.savefig("out/loss_curve.png", dpi=150)