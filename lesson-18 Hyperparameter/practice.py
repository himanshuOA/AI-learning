from common import *
from sklearn.metrics import classification_report
# model= make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=9))
# s=cross_val_score(model, X, y, cv=skf)
# print(s.mean(),s.std())

from sklearn.model_selection import GridSearchCV

# model=make_pipeline(StandardScaler(), DecisionTreeClassifier(random_state=0))
# grid={"decisiontreeclassifier__max_depth":[2,3,4,6,8]}

# s=GridSearchCV(model,grid,cv=skf).fit(X,y)
# print(s.best_params_,s.best_score_)
# # print(model.named_steps)

model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=9))
# s=cross_val_score(model, X, y, cv=skf)
# print(s.mean(),s.std())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
model.fit(Xtr, ytr)
print(classification_report(yte, model.predict(Xte)))