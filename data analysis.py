import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    try:
        # Task 1: Load and Explore the Dataset
        url = 'https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv'
        df = pd.read_csv(url)
        
        # Display first few rows
        print("First 5 rows of the dataset:")
        print(df.head())
        
        # Explore data types and missing values
        print("\nDataset info:")
        print(df.info())
        print("\nMissing values per column:")
        print(df.isnull().sum())
        
        # Clean dataset - fill or drop missing values if any
        if df.isnull().values.any():
            df = df.dropna()
            print("\nMissing values dropped.")
        else:
            print("\nNo missing values to handle.")
        
        # Task 2: Basic Data Analysis
        print("\nDescriptive statistics:")
        print(df.describe())
        
        # Group by species and compute mean of numerical columns
        avg_petal_length = df.groupby('species')['petal_length'].mean()
        print("\nMean of numerical columns by species:")
        print(avg_petal_length)
        
        # Task 3: Data Visualization
        # Set seaborn style
        sns.set(style="whitegrid")
        
        # 1. Line chart (Using sample index as x)
        plt.figure(figsize=(8, 5))
        for species in df['species'].unique():
            subset = df[df['species'] == species]
            plt.plot(subset.index, subset['sepal_length'], label=species)
        plt.title("Sepal Length by Sample Index")
        plt.xlabel("Sample Index")
        plt.ylabel("Sepal Length (cm)")
        plt.legend()
        plt.show()
        
        # 2. Bar chart - Average petal length per species
        plt.figure(figsize=(6, 4))
        avg_petal_length.plot(kind='bar', color='skyblue')
        plt.title("Average Petal Length by Species")
        plt.xlabel("Species")
        plt.ylabel("Average Petal Length (cm)")
        plt.show()
        
        # 3. Histogram - Distribution of sepal width
        plt.figure(figsize=(6, 4))
        plt.hist(df['sepal_width'], bins=15, color='orange', edgecolor='black')
        plt.title("Distribution of Sepal Width")
        plt.xlabel("Sepal Width (cm)")
        plt.ylabel("Frequency")
        plt.show()
        
        # 4. Scatter plot - Sepal length vs Petal length
        plt.figure(figsize=(6, 5))
        sns.scatterplot(data=df, x='sepal_length', y='petal_length', hue='species', palette='deep')
        plt.title("Sepal Length vs Petal Length by Species")
        plt.xlabel("Sepal Length (cm)")
        plt.ylabel("Petal Length (cm)")
        plt.legend(title='Species')
        plt.show()
        
        # Findings / Observations
        print("\nObservations:")
        print("- Setosa species tends to have smaller petal length and sepal length compared to Versicolor and Virginica.")
        print("- Sepal width appears approximately normally distributed.")
        print("- Petal length is a good distinguishing feature among species.")
    
    except FileNotFoundError:
        print("Error: Dataset file not found.")
    except pd.errors.EmptyDataError:
        print("Error: Dataset file is empty.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
