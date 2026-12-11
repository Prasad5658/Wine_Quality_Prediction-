
import pandas as pd
import numpy as np
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error


class WineQuality:

    # Constructor
    def __init__(self):
        try:
            self.df = pd.read_csv("C:/Users/koula/Downloads/Weekend_Task/WineQT.csv")

            print("Dataset Loaded Successfully")
            print("Dataset Shape:", self.df.shape)

            # Remove Id column
            self.df = self.df.drop("Id", axis=1, errors="ignore")

            # Independent and dependent variables
            self.X = self.df.drop("quality", axis=1)
            self.y = self.df["quality"]

            self.scaler = StandardScaler()

            self.model = KNeighborsClassifier(n_neighbors=5)

        except Exception as e:
            print("Error in constructor:", e)
            raise

    # Split Dataset
    def split_data(self):
        try:
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X,self.y,test_size=0.2,random_state=42)

            print("\nTraining Data:", self.X_train.shape)
            print("Testing Data:", self.X_test.shape)

        except Exception as e:
            print("Error in split_data:", e)
            raise

    # Feature Scaling
    def feature_scaling(self):
        try:
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)

            print("\nFeature Scaling Completed")

        except Exception as e:
            print("Error in feature_scaling:", e)
            raise

    # Model Training
    def train_model(self):
        try:
            self.model.fit(self.X_train, self.y_train)

            print("\nKNN Model Trained Successfully")

        except Exception as e:
            print("Error in train_model:", e)
            raise

    # Model Evaluation
    def evaluate_model(self):
        try:
            train_pred = self.model.predict(self.X_train)
            test_pred = self.model.predict(self.X_test)

            train_accuracy = accuracy_score(self.y_train, train_pred)
            test_accuracy = accuracy_score(self.y_test, test_pred)

            mse = mean_squared_error(self.y_test, test_pred)
            rmse = np.sqrt(mse)

            print("\nModel Evaluation")
            print("--------------------------------")

            print("Training Accuracy:", train_accuracy * 100, "%")
            print("Testing Accuracy:", test_accuracy * 100, "%")

            print("MSE:", mse)
            print("RMSE:", rmse)

        except Exception as e:
            print("Error in evaluate_model:", e)
            raise

    # Save Model
    def save_model(self):
        try:
            os.makedirs("models", exist_ok=True)

            with open("models/wine_quality_model.pkl", "wb") as file:
                pickle.dump((self.model, self.scaler), file)

            print("\nModel Saved Successfully")

        except Exception as e:
            print("Error in save_model:", e)
            raise

    # Main Method
    def main(self):
        try:
            self.split_data()
            self.feature_scaling()
            self.train_model()
            self.evaluate_model()
            self.save_model()

        except Exception as e:
            print("Error in main:", e)


# Main Execution
if __name__ == "__main__":

    obj = WineQuality()
    obj.main()
