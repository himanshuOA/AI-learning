# Without looking at the notes, build a pipeline of StandardScaler and
#KNeighborsClassifier(n_neighbors=5) . Split with test_size=0.2, random_state=0 . Fit it and
#print the accuracy on the test

from common import *
Xtr,Xte,ytr,yte=train_test_split(X,y, test_size=0.2, random_state=0)
model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5))
model.fit(Xtr,ytr)
print(model.score(Xte,yte))