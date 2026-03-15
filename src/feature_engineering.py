import pandas as pd

def create_features(df):
    # Age Binning
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 80]
    categorized_age = pd.cut(df['Age'], bins)
    df['Categorized_Age'] = categorized_age
    df = df.drop(['Age'], axis=1)
    age_columns = pd.get_dummies(df['Categorized_Age'], prefix='Age')
    df = pd.concat([df, age_columns], axis=1)
    df = df.drop(['Categorized_Age'], axis=1)

    # Encode sex
    gender_columns = pd.get_dummies(df['Sex'], prefix='Sex')
    df = pd.concat([df, gender_columns], axis=1)
    df = df.drop(['Sex'], axis=1)

    # Encode embarked
    embarked_columns = pd.get_dummies(df['Embarked'], prefix='Embarked')
    df = pd.concat([df, embarked_columns], axis=1)
    df = df.drop(['Embarked'], axis=1)

    # Encode Pclass
    pclass_columns = pd.get_dummies(df['Pclass'], prefix='Pclass')
    df = pd.concat([df, pclass_columns], axis=1)
    df = df.drop(['Pclass'], axis=1)

    # Drop unnecessary columns
    df = df.drop(['Name', 'Ticket', 'PassengerId'], axis=1)
    
    return df