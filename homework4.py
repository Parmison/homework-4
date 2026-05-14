import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

DF = pd.read_csv("/Users/parmisazizi/Downloads/Coding Documents/ML and AI/cars.csv")

label_encoder = preprocessing.LabelEncoder()

DF["buying"] = label_encoder.fit_transform(DF["buying"])
DF["maint"] = label_encoder.fit_transform(DF["maint"])
DF["doors"] = label_encoder.fit_transform(DF["doors"])
DF["persons"] = label_encoder.fit_transform(DF["persons"])
DF["lug_boot"] = label_encoder.fit_transform(DF["lug_boot"])
DF["safety"] = label_encoder.fit_transform(DF["safety"])

print(DF.head())

x = DF[["buying","maint","doors","persons","lug_boot","safety"]]
y = DF["class"]

xtrain, xtest, ytrain, ytest = train_test_split(x,y,test_size = 0.2, random_state = 13)

LR_model = LogisticRegression()
LR_model.fit(xtrain,ytrain)

ypred = LR_model.predict(xtest)
matrix = confusion_matrix(ytest,ypred)
sns.heatmap(matrix,annot = True)

plt.title("confusion matrix")
plt.xlabel("predicted")
plt.ylabel("actual")
plt.show()

print(classification_report(ytest,ypred))