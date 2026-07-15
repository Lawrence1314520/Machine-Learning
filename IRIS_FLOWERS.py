from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = load_iris()

X = data.data
y = data.target

X_train,X_test,y_train,y_test = train_test_split(
    X,y,test_size=0.5
)

model = LogisticRegression()

model.fit(X_train,y_train)

print(model.score(X_test,y_test))

prediction = model.predict(X_test)

print(prediction)
print(y_test)