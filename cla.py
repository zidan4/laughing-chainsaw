import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def load_data():
    # Load the Iris dataset
    iris = load_iris()
    X = iris.data
    y = iris.target

    # Create a DataFrame for better visualization
    df = pd.DataFrame(data=X, columns=iris.feature_names)
    df['target'] = y

    return df

df = load_data()

def split_data(df, test_size=0.2, random_state=42):
    # Split the dataset into training and testing sets
    X = df.drop('target', axis=1)
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = split_data(df)

model = LogisticRegression()
model.fit(X_train, y_train)
res = model.score(X_test, y_test)
print(f"Accuracy: {res:.4f}")

y_pred = model.predict(X_test)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
