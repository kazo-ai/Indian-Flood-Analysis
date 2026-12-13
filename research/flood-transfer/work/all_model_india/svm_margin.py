"""A compute-bounded RBF SVM option with a monotonic score transform."""
from pathlib import Path
from scipy.special import expit
from sklearn.svm import SVC
import run

root = Path(__file__).resolve().parent
run.RESULTS = root / "svm_margin"
run.RESULTS.mkdir(exist_ok=True)

class MarginSVC(SVC):
    def predict_proba(self, x):
        p = expit(self.decision_function(x))
        return __import__("numpy").column_stack((1 - p, p))

def build(name):
    model = run.repo.make_svm_rbf()
    model.set_params(classifier=MarginSVC(kernel="rbf", C=1.0, gamma="scale", probability=False,
                                         cache_size=768, random_state=42))
    return model

run.build = build
if __name__ == "__main__":
    run.setup()
    print(*run.evaluate("M20 RBF-SVM"), flush=True)
