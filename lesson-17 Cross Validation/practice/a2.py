#A2 Print the mean and the std that the scaler inside your pipeline learned.
#Hint: named_steps , then mean_ and scale_ .

from common import *

Xtr,Xte,ytr,yte=train_test_split(X,y, test_size=0.2, random_state=0)
model=make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5))
model.fit(Xtr,ytr)
print(model.score(Xte,yte))
print(model.mean)