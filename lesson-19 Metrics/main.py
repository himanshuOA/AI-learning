from common import *
from sklearn.metrics import confusion_matrix, classification_report

model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9))
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
model.fit(Xtr, ytr)
pred = model.predict(Xte)

print(confusion_matrix(yte, pred))
print(classification_report(yte, pred))

print("accuracy:", cross_val_score(model, X, y, cv=skf).mean().round(3))
print("f1      :", cross_val_score(model, X, y, cv=skf, scoring="f1").mean().round(3))