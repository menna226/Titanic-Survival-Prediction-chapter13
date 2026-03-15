from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_models(models, x_validation, y_validation):
    results = {}

    for name, model in models.items():
        predictions = model.predict(x_validation)

        accuracy = accuracy_score(y_validation, predictions)
        precision = precision_score(y_validation, predictions)
        recall = recall_score(y_validation, predictions)
        f1 = f1_score(y_validation, predictions)

        results[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }

        print(f"{name} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")

    return results

def evaluate_final_model(model, x_test, y_test, modelname='Best Model'):
    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"Final Model {modelname} - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1:.4f}")

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }