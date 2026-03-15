import pandas as pd;

def load_data(file_path):
    """
    Loads data from a CSV file and returns a pandas DataFrame.

    Args:
        file_path (str): The path to the CSV file.

    Returns:
        pd.DataFrame: The loaded data as a pandas DataFrame.
    """
    return pd.read_csv(file_path)

def explore_data(df):
    """
    Explores the data by printing basic information and statistics.

    Args:
        df (pd.DataFrame): The DataFrame to explore.
    """
    print("Shape of the DataFrame:", df.shape)
    print("\nColumns: ")
    print(df.columns)
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("\nFirst rows:")
    print(df.head())