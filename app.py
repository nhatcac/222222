import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron

# 1. Tạo dữ liệu
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])

# --- PHẦN VẼ HEATMAP CORRELATION ---
# Chuyển dữ liệu thành DataFrame để tính tương quan
df = pd.DataFrame(X, columns=['Feature_1', 'Feature_2'])
df['Target'] = y

# Tính ma trận tương quan
corr_matrix = df.corr()

# Vẽ Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Heatmap Correlation - Cổng AND")
plt.show()
# -----------------------------------

# 2. Huấn luyện Perceptron (như cũ)
model = Perceptron(max_iter=100, eta0=0.1, random_state=42)
model.fit(X, y)

print("Kết quả cổng AND:")
for inputs in X:
    output = model.predict([inputs])
    print(f"Input: {inputs} -> Output: {output[0]}")