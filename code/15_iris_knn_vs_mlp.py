# Bài hoạt động (slide 83): so sánh k-NN và MLP trên Iris
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix

X, y = load_iris(return_X_y=True)
# Chia 70% huấn luyện, 30% kiểm tra, giữ đúng tỉ lệ 3 loài
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

models = {
    "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "MLP (16,8)": make_pipeline(StandardScaler(),
                                MLPClassifier((16, 8), max_iter=2000, random_state=0)),
}
for name, m in models.items():
    m.fit(X_tr, y_tr)  # pipeline chỉ học chuẩn hóa trên tập train
    s = cross_val_score(m, X, y, cv=5)
    print(f"{name}: train={m.score(X_tr, y_tr):.3f} test={m.score(X_te, y_te):.3f} "
          f"CV={s.mean():.3f} +/- {s.std():.3f}")
    print(confusion_matrix(y_te, m.predict(X_te)))
