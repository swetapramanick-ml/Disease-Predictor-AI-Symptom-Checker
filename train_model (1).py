import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

def main():
    print("Loading dataset...")
    # Load dataset
    df = pd.read_csv('disease_symptom_dataset_5000.csv')

    # Features (symptoms)
    X = df.drop(['disease', 'id'], axis=1)
    
    # Target (disease names)
    y = df['disease']

    print("Encoding target labels...")
    # Initialize LabelEncoder to convert disease names to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Split dataset into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

    print("Training RandomForest model...")
    # Initialize and train RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print("Evaluating model...")
    # Predict on test set
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("Saving model and encoder...")
    # Save the model and the label encoder
    joblib.dump(model, 'model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("Saved model.pkl and label_encoder.pkl successfully.")

if __name__ == "__main__":
    main()
