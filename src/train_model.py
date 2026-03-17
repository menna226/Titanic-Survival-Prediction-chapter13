from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble import AdaBoostClassifier

def train_models(df):
    x = df.drop('Survived', axis=1)
    y = df['Survived']

    # Split the data into training, validation, and test sets
    x_train, x_temp, y_train, y_temp = train_test_split(x, y, test_size=0.4, random_state=42)
    x_validation, x_test, y_validation, y_test = train_test_split(x_temp, y_temp, test_size=0.5, random_state=42)

    models = {}

    # Logistic Regression
    lr_model = LogisticRegression(max_iter=1000)
    lr_model.fit(x_train, y_train)
    models['Logistic Regression'] = lr_model

    # Decision Tree
    dt_model = DecisionTreeClassifier()
    dt_model.fit(x_train, y_train)
    models['Decision Tree'] = dt_model

    # Naive Bayes
    nb_model = GaussianNB()
    nb_model.fit(x_train, y_train)
    models['Naive Bayes'] = nb_model

    # Random Forest
    rf_model = RandomForestClassifier()
    rf_model.fit(x_train, y_train)
    models['Random Forest'] = rf_model

    # Gradient Boosting
    gb_model = GradientBoostingClassifier()
    gb_model.fit(x_train, y_train)
    models['Gradient Boosting'] = gb_model

    # AdaBoost
    ada_model = AdaBoostClassifier()
    ada_model.fit(x_train, y_train)
    models['AdaBoost'] = ada_model

    # Support Vector Machine
    svm_model = SVC()
    svm_model.fit(x_train, y_train)
    models['SVM'] = svm_model

    return models, x_train, y_train, x_validation, y_validation, x_test, y_test