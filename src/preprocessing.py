import pandas as pd;

def clean_data(df):
    """
    Cleans the data by handling missing values.

    Args:
        df (pd.DataFrame): The DataFrame to clean.

    Returns:
        pd.DataFrame: The cleaned DataFrame.
    """
    # fill missing age with median
    df['Age'] = df['Age'].fillna(df['Age'].median())

    # fill missing embarked
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

    # drop capin because too many missing values
    df = df.drop(columns=['Cabin'])
    
    return df