import numpy as np
from sklearn.metrics import accuracy_score, f1_score

y    = np.array([1]*10 + [0]*90)   # 10 spam, 90 ham
# lazy = np.zeros(100, dtype=int)    # model ne sabko "ham" bola

# print("accuracy:", accuracy_score(y, lazy))
# print("f1      :", f1_score(y, lazy))

eager = np.ones(100, dtype=int)    # har email ko spam bola
print("accuracy:", accuracy_score(y, eager))
print("f1      :", f1_score(y, eager))