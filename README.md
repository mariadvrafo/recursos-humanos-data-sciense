# Predicción de rotación o abandono de Empleados 

##  Objectivo
Predecir la probabilidad de que un empleado se vuelva inactivo (rotación / churn).

---

## Dataset
- 3520 registros
- Características:
- Género
- Región
- Nivel educativo
- Jornada y Modalidad (remoto/presencial)
- Estado (activo/inactivo)
- Función 
- Área o Departamentos 

Se realizó ingeniería de variables creando:

antiguedad: días desde la fecha de contratación
  
---

##  Proceso de datos
- Limpieza de datos
- Conversión de fechas
- Creación de variable objetivo (target)
- Eliminación de variables con fuga de información (ej: Fecha Baja)
- Eliminación de identificadores irrelevantes (ID Empleado)
- Codificación de variables categóricas mediante OneHotEncoder
- Escalado de variables numéricas

Se utilizó Pipeline y ColumnTransformer para evitar data leakage.


---

##  Modelos


Se entrenaron y compararon los siguientes modelos:

- Regresión Logística
- Random Forest
- XGBoost
- Gradient Boosting

---

## Resultados

- Modelo  Regresión Logística se obtuvo ROC-AUC ~0.51
- Modelo  Random Forest se obtuvo ROC-AUC~0.46
- Modelo  XGBoost se obtuvo ROC-AUC~0.47
- Modelo Gradient Boosting se obtuvo ROC-AUC~0.48
---

##  Insights

- El modelo solo puede apoyarse en la antigüedad, el resto aporta casi nada.
- La rotación es bastante pareja (~47% – 53%) en los diferentes departamentos pero el departamento de Finanzas y Contabilidad tiene la mayor tasa de rotación.
- El trabajo remoto NO reduce la rotación en este dataset.
- Empleados con mayor formación tienden a permanecer más tiempo en la organización.
- No se identifican diferencias regionales significativas en la rotación
---



##  Future Work

- Incorporar nuevas variables relevantes.
- Explorar técnicas de segmentación (clustering)

---

##  Tecnologías Utilizadas

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost

---

##  Conclusión

El dataset no contiene variables clave necesarias para modelar correctamente la rotación de empleados.
