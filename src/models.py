import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import mean_squared_error, r2_score
from preprocessing import load_data, clean_data, encode_data, split_features


# ==============================
# CARGA Y PREPARACIÓN DE DATOS
# ==============================


def load_data(path):
    return pd.read_csv(path, sep=";")

df = load_data("data/r_h.csv")


# 1 = Inactivo (abandono es el evento que se quiere predecir), 0 = Activo (permanece)

df["Estatus"] = df["Estatus"].str.strip()
df["target"] = df["Estatus"].map({"Activo": 0, "Inactivo": 1})


assert df["target"].isnull().sum() == 0

df["Fecha Contratación"] = pd.to_datetime(df["Fecha Contratación"], dayfirst=True)

#Cambiamos la variable  Fecha Contratación por antiguedad

df["antiguedad"] = (pd.Timestamp("today") - df["Fecha Contratación"]).dt.days

# ==============================
#Separar Variables
# ==============================

X = df.drop(columns=["ID Empleado","Estatus", "target", "Fecha Baja", "Fecha Contratación"]) # ❗ ELIMINAR DATA LEAKAGE o fuga de datos
y = df["target"]

# ==============================
#Identificar tipos de columnas
# ==============================
cat_cols = X.select_dtypes(include=["object"]).columns
num_cols = X.select_dtypes(include=["int64", "float64"]).columns

# ==============================
# Preprocesamiento
# ==============================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ]
)



print("Distribución del target:")
print(y.value_counts())

print("\nValores únicos en target:")
print(y.unique())
print(df["Estatus"].unique())

# ==============================
# Test SPLIT /Train
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,stratify=y
)


# ==============================
# MODELO Regresion Logística
# ==============================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# ==============================
# ENTRENAMIENTO
# ==============================
model.fit(X_train, y_train)

# Predicción
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# ==============================
# EVALUACIÓN
# ==============================

print("Classification Report Regresion Logística:\n", classification_report(y_test, y_pred))

print("Confusion Matrix Regresion Logística:\n", confusion_matrix(y_test, y_pred))

print("ROC-AUC Regresion Logística:", roc_auc_score(y_test, y_prob))

# ==============================
# MODELO RANDOM FOREST
# ==============================

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_split=5,
    random_state=42
))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluación
print("Classification Report RANDOM FOREST:\n", classification_report(y_test, y_pred))
print("Confusion Matrix RANDOM FOREST:\n", confusion_matrix(y_test, y_pred))
print("ROC-AUC RANDOM FOREST:", roc_auc_score(y_test, y_prob))


# ==============================
# feature  importance
# ==============================

importances = model.named_steps["classifier"].feature_importances_
features = model.named_steps["preprocessor"].get_feature_names_out()

feat_imp = pd.DataFrame({
    "feature": features,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print(feat_imp.head(10))



# ==============================
# Modelo XGBoost
# ==============================

#pip install xgboost
from xgboost import XGBClassifier

model_xgb = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        use_label_encoder=False,
        eval_metric="logloss"
    ))
])

# Entrenamiento
model_xgb.fit(X_train, y_train)

# Predicción
y_pred_xgb = model_xgb.predict(X_test)
y_prob_xgb = model_xgb.predict_proba(X_test)[:, 1]

# Evaluación
print("Classification Report XGBoost:\n", classification_report(y_test, y_pred_xgb))
print("Confusion Matrix XGBoost:\n", confusion_matrix(y_test, y_pred_xgb))
print("ROC-AUC XGBoost:", roc_auc_score(y_test, y_prob_xgb))

# ==============================
#  Modelo  Gradient Boosting
# ==============================
from sklearn.ensemble import GradientBoostingClassifier

model_gb = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    ))
])

model_gb.fit(X_train, y_train)

y_pred_gb = model_gb.predict(X_test)
y_prob_gb = model_gb.predict_proba(X_test)[:, 1]

print("Classification Report Gradient Boosting:\n", classification_report(y_test, y_pred_gb))
print("Confusion Matrix Gradient Boosting:\n", confusion_matrix(y_test, y_pred_gb))
print("ROC-AUC Gradient Boosting:", roc_auc_score(y_test, y_prob_gb))


#===========================
#Análisis descriptivo (EDA)
#===========================

#¿Qué departamento tiene mayor rotación?

rotacion_depto = df.groupby("Departamento")["target"].mean().sort_values(ascending=False)

print(rotacion_depto)

rotacion_depto.plot(kind="bar")
plt.title("Rotación por Departamento")
plt.ylabel("Tasa de abandono")
plt.show()


#¿El trabajo remoto reduce el abandono?
rotacion_trabajo = df.groupby("Modalidad")["target"].mean()

print(rotacion_trabajo)

#. ¿El nivel educativo influye?
rotacion_educacion = df.groupby("Educación")["target"].mean().sort_values(ascending=False)

print(rotacion_educacion)

#¿Cuáles son las regiones críticas?

rotacion_region = df.groupby("Unidad")["target"].mean().sort_values(ascending=False)

print(rotacion_region)







