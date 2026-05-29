import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
# load dataset
data = pd.read_csv("heart.csv")
# features and target
X = data.drop("target",axis=1)
y = data["target"]
# split dataset
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
# create model
model=LogisticRegression(max_iter=1000)
# train model
model.fit(X_train,y_train)
# predictions
predictions = model.predict(X_test)
# accuracy
accuracy = accuracy_score(y_test,predictions)
#output
print("Predictions: ")
print(predictions)
print("Accuracy: ")
print(accuracy)
print("Classification Report: ")
print(classification_report(y_test,predictions))