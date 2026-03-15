from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

def svm_grid_search(x_train, y_train):
    # Define the parameter grid for SVM
    svm_parameters = {
        'kernel': ['rbf'],
        'C': [0.01, 0.1, 1, 10, 100],
        'gamma': [0.01, 0.1, 1, 10, 100]
    }

    # Create an SVM model
    svm_model = SVC()

    # Perform grid search with cross-validation
    svm_grid_search = GridSearchCV(estimator=svm_model, 
                                   param_grid=svm_parameters, 
                                   cv=5, 
                                   scoring = 'accuracy')
    svm_grid_search.fit(x_train, y_train)
    
    # Print the best parameters and best score
    print("Best Parameters for SVM:", svm_grid_search.best_params_)
    print("Best Accuracy for SVM:", svm_grid_search.best_score_)
    svm_winner = svm_grid_search.best_estimator_
    return svm_winner