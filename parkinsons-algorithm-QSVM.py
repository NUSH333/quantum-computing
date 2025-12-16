import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from qiskit.utils import QuantumInstance

from qiskit_aer import Aer
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import QuantumKernel

# =========================
# Load dataset
# =========================
df = pd.read_csv("parkinsons.data")

# =========================
# Features & labels
# =========================
X = df.drop(columns=["name", "status"]).values 
y =df["status"].values
   # status (0/1)

# Normalize
X = MinMaxScaler().fit_transform(X)

# QSVM requires features = qubits
X = X[:, :9]

# =========================
# Train / Test split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# =========================
# Quantum feature map
# =========================
feature_map = ZZFeatureMap(feature_dimension=9, reps=2)

# =========================
# Backend
# =========================
backend = Aer.get_backend("statevector_simulator")

# =========================
# Quantum kernel (QSVM)
# =========================
qi = QuantumInstance(backend)

qkernel = QuantumKernel(
    feature_map=feature_map,
    quantum_instance=qi
)

qsvm = SVC(kernel=qkernel.evaluate)
qsvm.fit(X_train, y_train)

# =========================
# Results
# =========================
print("\nQSVM Accuracy:", qsvm.score(X_test, y_test))
y_pred = qsvm.predict(X_test)


print("\nPredicted vs Actual labels :\n")

print("Index\tPredicted\tActual")
for i, (pred, actual) in enumerate(zip(y_pred, y_test)):
    print(f"{i}\t{pred}\t\t{actual}")
