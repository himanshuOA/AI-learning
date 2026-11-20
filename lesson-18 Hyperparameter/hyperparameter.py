from common import *
from sklearn.model_selection import GridSearchCV

model = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid = {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 11, 15,100]}

g = GridSearchCV(model, grid, cv=skf).fit(X, y)
print(g.best_params_, g.best_score_)