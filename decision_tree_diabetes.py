"""Implementasi Decision Tree untuk prediksi Diabetes Melitus Tipe 2
Mengikuti alur makalah (Aditya et al., 2024, MALCOM 4(3)):
  Data -> Preprocessing (cek null, map label, min-max) -> Decision Tree -> K-Fold CV (K=5)
  -> Confusion Matrix, akurasi, presisi, recall, f1-score.
Parameter: criterion='entropy', splitter='best', max_depth=None,
           min_samples_split=4, min_samples_leaf=10; split data 80:20.

Semua hasil disimpan otomatis ke folder 'output/' (dibuat jika belum ada).
"""
import os
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # simpan gambar tanpa perlu jendela GUI
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_predict
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, ConfusionMatrixDisplay)

# ---------- Folder output ----------
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def simpan(nama):
    return os.path.join(OUTPUT_DIR, nama)

# 1. Pengumpulan data
df = pd.read_csv("dataset_diabetes_mlati_sintetis.csv")
print("Bentuk data:", df.shape)

# 2. Preprocessing
print("\nNilai null per kolom:\n", df.isnull().sum())
df["catatan"] = df["catatan"].map({"Terkena": 1, "Tidak Terkena": 0})

fitur = ["usia", "tekanan_darah", "bmi", "gdp"]
X, y = df[fitur], df["catatan"]

# Min-max normalization: X_new = (X - min) / (max - min)
scaler = MinMaxScaler()
X_norm = pd.DataFrame(scaler.fit_transform(X), columns=fitur)
X_norm.assign(catatan=y).to_csv(simpan("dataset_ternormalisasi.csv"), index=False)

# 3. Split 80:20 (160 training, 40 testing)
X_train, X_test, y_train, y_test = train_test_split(
    X_norm, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTraining: {len(X_train)} | Testing: {len(X_test)}")

# 4. Model Decision Tree
model = DecisionTreeClassifier(
    criterion="entropy", splitter="best", max_depth=None,
    min_samples_split=4, min_samples_leaf=10, random_state=42)
model.fit(X_train, y_train)

aturan = export_text(model, feature_names=fitur)
print("\nAturan pohon keputusan:\n", aturan)
with open(simpan("aturan_pohon_keputusan.txt"), "w", encoding="utf-8") as f:
    f.write(aturan)

# 5. K-Fold Cross Validation (K=5)
kf = KFold(n_splits=5, shuffle=True, random_state=42)
print("Hasil K-Fold Cross Validation:")
hasil_fold = []
for i, (tr, te) in enumerate(kf.split(X_norm), start=1):
    m = DecisionTreeClassifier(criterion="entropy", splitter="best", max_depth=None,
                               min_samples_split=4, min_samples_leaf=10, random_state=42)
    m.fit(X_norm.iloc[tr], y.iloc[tr])
    acc = accuracy_score(y.iloc[te], m.predict(X_norm.iloc[te]))
    hasil_fold.append({"fold": i, "akurasi": round(acc, 3)})
    print(f"  Fold {i}: akurasi = {acc:.3f}")
df_fold = pd.DataFrame(hasil_fold)
rata_cv = df_fold["akurasi"].mean()
print(f"  Rata-rata akurasi = {rata_cv:.3f}")
df_fold.to_csv(simpan("hasil_kfold.csv"), index=False)

# 6. Evaluasi: confusion matrix dari prediksi cross-validation seluruh data (200)
y_pred_cv = cross_val_predict(model, X_norm, y, cv=kf)
cm = confusion_matrix(y, y_pred_cv)
tn, fp, fn, tp = cm.ravel()
akurasi = accuracy_score(y, y_pred_cv)
presisi = precision_score(y, y_pred_cv, average="macro")
recall = recall_score(y, y_pred_cv, average="macro")
f1 = f1_score(y, y_pred_cv, average="macro")
acc_test = accuracy_score(y_test, model.predict(X_test))

print(f"\nConfusion Matrix (CV, 200 data): TP={tp}, FP={fp}, FN={fn}, TN={tn}")
print(f"Akurasi : {akurasi:.3f}")
print(f"Presisi : {presisi:.3f}")
print(f"Recall  : {recall:.3f}")
print(f"F1-score: {f1:.3f}")
print(f"\n[Tambahan] Akurasi pada 40 data uji: {acc_test:.3f}")

pd.DataFrame({"Prediksi": ["True Positive", "False Positive", "False Negative", "True Negative"],
              "Jumlah": [tp, fp, fn, tn]}).to_csv(simpan("confusion_matrix.csv"), index=False)
pd.DataFrame({"Parameter": ["Akurasi", "Presisi", "Recall", "F1-score"],
              "Nilai": [round(akurasi, 3), round(presisi, 3), round(recall, 3), round(f1, 3)]}
             ).to_csv(simpan("evaluasi.csv"), index=False)

with open(simpan("ringkasan_hasil.txt"), "w", encoding="utf-8") as f:
    f.write("RINGKASAN HASIL - Decision Tree Diabetes Melitus Tipe 2\n")
    f.write("=" * 55 + "\n")
    f.write(f"Jumlah data      : {len(df)} (training {len(X_train)}, testing {len(X_test)})\n")
    f.write("Parameter        : criterion=entropy, splitter=best, max_depth=None,\n")
    f.write("                   min_samples_split=4, min_samples_leaf=10\n\n")
    f.write("K-Fold Cross Validation (K=5):\n")
    for r in hasil_fold:
        f.write(f"  Fold {r['fold']}: {r['akurasi']:.3f}\n")
    f.write(f"  Rata-rata: {rata_cv:.3f}\n\n")
    f.write(f"Confusion Matrix: TP={tp}, FP={fp}, FN={fn}, TN={tn}\n")
    f.write(f"Akurasi : {akurasi:.3f}\nPresisi : {presisi:.3f}\n")
    f.write(f"Recall  : {recall:.3f}\nF1-score: {f1:.3f}\n\n")
    f.write(f"Akurasi pada 40 data uji: {acc_test:.3f}\n")

# 7. Visualisasi (disimpan terpisah dan gabungan)
plt.figure(figsize=(16, 8))
plot_tree(model, feature_names=fitur, class_names=["Tidak Terkena", "Terkena"],
          filled=True, fontsize=9)
plt.title("Pohon Keputusan")
plt.tight_layout()
plt.savefig(simpan("pohon_keputusan.png"), dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(cm, display_labels=["Tidak Terkena", "Terkena"]).plot(ax=ax, cmap="Blues")
ax.set_title("Confusion Matrix (5-Fold CV)")
plt.tight_layout()
plt.savefig(simpan("confusion_matrix.png"), dpi=150)
plt.close()

# 8. Simpan model dan scaler (untuk prediksi data baru)
joblib.dump(model, simpan("model_decision_tree.joblib"))
joblib.dump(scaler, simpan("scaler_minmax.joblib"))

print(f"\nSemua hasil disimpan di folder: {os.path.abspath(OUTPUT_DIR)}")
for nama in sorted(os.listdir(OUTPUT_DIR)):
    print("  -", nama)
