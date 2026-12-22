import matplotlib.pyplot as plt
import numpy as np

# 1. Membuat rentang nilai x (misalnya dari -50 sampai 150)
x = np.linspace(-50, 150, 400)

# 2. Menghitung nilai y sesuai persamaan
y = (21 - 0.2 * x) / 0.3

# 3. Membuat grafik
plt.figure(figsize=(8, 5))
plt.plot(x, y, label="y = (0.2x - 21) / 0.3", color="blue", linewidth=2)

# Menambahkan garis bantu sumbu X=0 dan Y=0
plt.axhline(0, color="black", linewidth=1)
plt.axvline(0, color="black", linewidth=1)

# Menambahkan judul, label sumbu, grid, dan legenda
plt.title("Grafik Persamaan Linear y = (0.2x - 21) / 0.3")
plt.xlabel("Sumbu X")
plt.ylabel("Sumbu Y")
plt.grid(True, linestyle="--", alpha=0.6)
plt.legend()

# 4. Menampilkan grafik
plt.show()
