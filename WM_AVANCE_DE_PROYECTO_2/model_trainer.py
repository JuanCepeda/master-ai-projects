import os
import joblib 
#joblib is a Python library (included by default in Anaconda and used internally by scikit-learn)
#designed for fast serialization (saving and loading) of Python objects that contain large numerical arrays,
#such as trained Machine Learning models.
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


class ModelTrainer:
    """Módulo 5: Entrenamiento de modelos de clasificación de sentimiento y clustering de tópicos."""

    def __init__(self, models_folder: str = "models"):
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.models_dir = os.path.join(self.base_dir, models_folder)
        os.makedirs(self.models_dir, exist_ok=True)

        # Vectorizador TF-IDF con unigramas y bigramas (ej. "no deja", "cobro doble")
        self.tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.classifier = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)

    def train_sentiment_model(self, df: pd.DataFrame) -> dict:
        """Compara dos configuraciones y guarda como principal la de mayor F1 ponderado."""
        df_valid = df.dropna(subset=["clean_text", "rating_category"]).copy()
        df_valid = df_valid[df_valid["clean_text"].str.strip() != ""]

        X = df_valid["clean_text"]
        y = df_valid["rating_category"]

        # División estratificada: 80% entrenamiento, 20% prueba
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        # Ambas configuraciones usan la misma partición para que la comparación sea justa.
        configurations = {
            "logistic_regression_balanced": {
                "vectorizer": TfidfVectorizer(max_features=1000, ngram_range=(1, 2)),
                "classifier": LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=42
                ),
            },
            "logistic_regression_unbalanced": {
                "vectorizer": TfidfVectorizer(max_features=1000, ngram_range=(1, 2)),
                "classifier": LogisticRegression(max_iter=1000, random_state=42),
            },
        }

        comparison = {}
        trained = {}
        for name, config in configurations.items():
            vectorizer = config["vectorizer"]
            classifier = config["classifier"]
            X_train_vec = vectorizer.fit_transform(X_train)
            X_test_vec = vectorizer.transform(X_test)
            classifier.fit(X_train_vec, y_train)
            y_pred = classifier.predict(X_test_vec)

            comparison[name] = {
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision_weighted": round(float(precision_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )), 4),
                "recall_weighted": round(float(recall_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )), 4),
                "f1_weighted": round(float(f1_score(
                    y_test, y_pred, average="weighted", zero_division=0
                )), 4),
                "test_samples": int(len(y_test)),
            }
            trained[name] = (vectorizer, classifier, X_test_vec, y_pred)
            print(
                f"{name}: accuracy={comparison[name]['accuracy']:.3f}, "
                f"F1 ponderado={comparison[name]['f1_weighted']:.3f}"
            )

        best_name = max(comparison, key=lambda name: comparison[name]["f1_weighted"])
        self.tfidf, self.classifier, X_test_vec, y_pred = trained[best_name]

        # Guardar la comparación para evaluación, reporte y trazabilidad.
        comparison_path = os.path.join(self.models_dir, "model_comparison.json")
        with open(comparison_path, "w", encoding="utf-8") as f:
            import json
            json.dump({"configurations": comparison, "selected_model": best_name},
                      f, indent=4, ensure_ascii=False)

        # Guardar el modelo con mayor F1 ponderado para las siguientes etapas.
        joblib.dump(self.tfidf, os.path.join(self.models_dir, "tfidf_vectorizer.joblib"))
        joblib.dump(self.classifier, os.path.join(self.models_dir, "sentiment_logreg.joblib"))
        print(f"Configuración seleccionada por F1 ponderado: {best_name}")
        print(f"Modelo y comparación guardados en: {self.models_dir}")

        return {
            "model_comparison": comparison,
            "selected_model": best_name,
            "X_test_text": X_test,
            "X_test_vec": X_test_vec,
            "y_test": y_test,
            "y_pred": y_pred,
        }

    def train_topic_model(self, df: pd.DataFrame, n_topics: int = 4, n_top_words: int = 6) -> list:
        """Entrena un modelo no supervisado (LDA) sobre reseñas insatisfechas para descubrir tópicos."""
        neg_reviews = df[df["rating"] <= 2]["clean_text"].dropna()
        neg_reviews = neg_reviews[neg_reviews.str.strip() != ""]

        if len(neg_reviews) < 10:
            print("Advertencia: Muy pocas reseñas negativas para extraer tópicos.")
            return []

        # LDA trabaja mejor con conteos de palabras crudas (CountVectorizer)
        extra_stopwords = ["te", "me", "se", "le", "lo", "la", "walmart", "app", "aplicacion"]
        count_vec = CountVectorizer(max_features=800, max_df=0.90, min_df=2, stop_words = extra_stopwords,)
        dtm = count_vec.fit_transform(neg_reviews)

        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(dtm)

        joblib.dump(count_vec, os.path.join(self.models_dir, "topic_vectorizer.joblib"))
        joblib.dump(lda, os.path.join(self.models_dir, "lda_topics.joblib"))

        feature_names = count_vec.get_feature_names_out()
        topics_summary = []

        print("\n--- TÓPICOS DETECTADOS EN QUEJAS (APRENDIZAJE NO SUPERVISADO - LDA) ---")
        for topic_idx, topic in enumerate(lda.components_):
            top_indices = topic.argsort()[: -n_top_words - 1 : -1]
            top_words = [feature_names[i] for i in top_indices]
            topic_str = ", ".join(top_words)
            topics_summary.append({"topic_id": topic_idx + 1, "keywords": topic_str})
            print(f"Tópico {topic_idx + 1}: {topic_str}")

        return topics_summary


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    processed_csv_path = os.path.join(current_dir, "data", "processed", "walmart_reviews_processed.csv")

    if os.path.exists(processed_csv_path):
        df_proc = pd.read_csv(processed_csv_path)
        trainer = ModelTrainer(models_folder="models")

        # 1. Entrenar modelo supervisado de sentimiento
        eval_bundle = trainer.train_sentiment_model(df_proc)

        # 2. Entrenar modelo no supervisado de tópicos sobre reseñas negativas
        trainer.train_topic_model(df_proc, n_topics=4, n_top_words=6)
    else:
        print(f"No se encontró el archivo procesado en: {processed_csv_path}")
        print("Ejecuta primero text_processor.py.")
