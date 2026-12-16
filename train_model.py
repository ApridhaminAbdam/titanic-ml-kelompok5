import pickle
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score


def train_and_save_model(csv_path="train.csv", model_path="rf_titanic_pickle.pkl"):
    # 1. Load Dataset
    df = pd.read_csv(csv_path)

    # 2. Pembersihan Data (Preprocessing)
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
    df = df.dropna(subset=["Embarked"])

    X = df[["Pclass", "Sex", "Age", "Fare"]]
    y = df["Survived"]

    # 3. Pembagian Data Training (80%) dan Testing (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. Baseline Model (Random Forest Default)
    rf_default = RandomForestClassifier(random_state=42)
    rf_default.fit(X_train, y_train)
    acc_default = accuracy_score(y_test, rf_default.predict(X_test))

    # 5. Hyperparameter Tuning dengan GridSearchCV
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10],
        "min_samples_split": [2, 5],
    }
    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    best_rf = grid_search.best_estimator_
    y_pred = best_rf.predict(X_test)
    y_prob = best_rf.predict_proba(X_test)[:, 1]
    acc_optimized = accuracy_score(y_test, y_pred)
    auc_optimized = roc_auc_score(y_test, y_prob)

    print(f"Akurasi Baseline (Default)   : {acc_default * 100:.2f}%")
    print(f"Akurasi Optimasi (GridSearch): {acc_optimized * 100:.2f}%")
    print(f"ROC-AUC Score                : {auc_optimized:.4f}")
    print(f"Parameter Terbaik            : {grid_search.best_params_}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # 6. Menyimpan Model ke File Pickle
    with open(model_path, "wb") as f:
        pickle.dump(best_rf, f)
    print(f"Model berhasil disimpan ke '{model_path}'")


if __name__ == "__main__":
    train_and_save_model()
