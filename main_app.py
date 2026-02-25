import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.multiclass import OneVsRestClassifier

# -----------------------------
# CONFIGURACIÓN
# -----------------------------
st.set_page_config(page_title="MNIST ML App", layout="wide")
st.title("🔢 Clasificación MNIST - Streamlit ML App")

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("⚙️ Configuración")

sample_size = st.sidebar.slider("Cantidad de muestras", 1000, 10000, 3000, step=1000)

model_option = st.sidebar.selectbox(
    "Selecciona el modelo",
    ("Logistic Regression", "SVM", "KNN", "Random Forest")
)

test_size = st.sidebar.slider("Tamaño del test (%)", 10, 40, 20)

# -----------------------------
# CARGA DE DATOS
# -----------------------------
@st.cache_data
def load_data(sample_size):
    mnist = fetch_openml('mnist_784', version=1)
    X = mnist.data.astype("float32")
    y = mnist.target.astype(int)

    # Normalizar
    X = X / 255.0

    return X[:sample_size], y[:sample_size]

X, y = load_data(sample_size)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size / 100, random_state=42
)

# -----------------------------
# MODELOS
# -----------------------------
if model_option == "Logistic Regression":
    model = LogisticRegression(max_iter=1000)

elif model_option == "SVM":
    model = SVC(probability=True)

elif model_option == "KNN":
    model = KNeighborsClassifier(n_neighbors=5)

elif model_option == "Random Forest":
    model = RandomForestClassifier(n_estimators=100)

# -----------------------------
# ENTRENAMIENTO
# -----------------------------
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# -----------------------------
# MÉTRICAS
# -----------------------------
st.header("📊 Métricas")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
col2.metric("Precision", f"{precision_score(y_test, y_pred, average='macro'):.3f}")
col3.metric("Recall", f"{recall_score(y_test, y_pred, average='macro'):.3f}")
col4.metric("F1 Score", f"{f1_score(y_test, y_pred, average='macro'):.3f}")

# -----------------------------
# MATRIZ DE CONFUSIÓN
# -----------------------------
st.subheader("Matriz de Confusión")

cm = confusion_matrix(y_test, y_pred)

fig_cm, ax_cm = plt.subplots(figsize=(8,6))
sns.heatmap(cm, annot=False, cmap="Blues", ax=ax_cm)
plt.xlabel("Predicción")
plt.ylabel("Real")
st.pyplot(fig_cm)

# -----------------------------
# CURVA ROC MULTICLASE
# -----------------------------
st.subheader("Curvas ROC (One-vs-Rest)")

y_test_bin = label_binarize(y_test, classes=np.unique(y))
n_classes = y_test_bin.shape[1]

model_ovr = OneVsRestClassifier(model)
model_ovr.fit(X_train, y_train)
y_score = model_ovr.predict_proba(X_test)

fig_roc, ax_roc = plt.subplots()

for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    ax_roc.plot(fpr, tpr, label=f"Clase {i} (AUC={roc_auc:.2f})")

ax_roc.plot([0, 1], [0, 1], 'k--')
ax_roc.set_xlabel("False Positive Rate")
ax_roc.set_ylabel("True Positive Rate")
ax_roc.legend()
st.pyplot(fig_roc)

# -----------------------------
# VISUALIZACIÓN PCA 2D
# -----------------------------
st.subheader("Visualización 2D con PCA + Frontera de Decisión")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_train)

model.fit(X_pca, y_train)

x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

fig_pca, ax_pca = plt.subplots(figsize=(8,6))
ax_pca.contourf(xx, yy, Z, alpha=0.3)
scatter = ax_pca.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y_train,
    s=15
)

st.pyplot(fig_pca)

# -----------------------------
# EJEMPLOS DE PREDICCIÓN
# -----------------------------
st.subheader("Ejemplos de Predicciones")

n_images = st.slider("Número de imágenes a mostrar", 5, 20, 10)

fig_img, axes = plt.subplots(1, n_images, figsize=(15,3))

for i in range(n_images):
    axes[i].imshow(X_test[i].reshape(28,28), cmap="gray")
    axes[i].set_title(f"Pred: {y_pred[i]}")
    axes[i].axis("off")

st.pyplot(fig_img)
