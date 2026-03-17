from src.data_loader import load_data, explore_data
from src.preprocessing import clean_data
from src.feature_engineering import create_features
from src.train_model import train_models
from src.evaluate import evaluate_models, evaluate_final_model
from src.visualization import survival_by_class, survival_by_gender
from src.grid_search import svm_grid_search

def main():
    # Load data
    df = load_data('data/titanic.csv')

    # Visualize data
    survival_by_gender(df)
    survival_by_class(df)

    # Explore data
    explore_data(df)

    # Clean data
    df = clean_data(df)

    # Create features
    df = create_features(df)

    # Train models
    models, x_train, y_train, x_validation, y_validation, x_test, y_test = train_models(df)

    # Run Grid Search for SVM
    svm_winner = svm_grid_search(x_train, y_train)
    models['SVM (Tuned)'] = svm_winner

    # Evaluate models
    results = evaluate_models(models, x_validation, y_validation)

    # Evaluate the best model on the test set
    best_model_name = max(results, key=lambda name: results[name]['accuracy'])
    best_model = models[best_model_name]
    evaluate_final_model(best_model, x_test, y_test, best_model_name)

    # Evaluate the tuned SVM model on the test set
    evaluate_final_model(svm_winner, x_test, y_test, 'SVM (Tuned)')

if __name__ == "__main__":
    main()