"""Downstream classifiers / regressors and metrics.

Hyper-parameters of the downstream models are tuned by an inner 5-fold grid
search on the outer training fold only.
"""
import numpy as np
from lifelines.utils import concordance_index
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef, mean_absolute_error,
                             mean_squared_error, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier, XGBRegressor

CLF_GRIDS = {
    "SVM": (lambda s: SVC(kernel="linear", random_state=s),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
    "DT": (lambda s: DecisionTreeClassifier(random_state=s),
           {"clf__max_depth": [3, 5, 10, 20], "clf__min_samples_leaf": [1, 5],
            "clf__class_weight": [None, "balanced"]}),
    "RF": (lambda s: RandomForestClassifier(n_estimators=500, n_jobs=1, random_state=s),
           {"clf__min_samples_leaf": [1, 5], "clf__class_weight": [None, "balanced_subsample"]}),
    "XGB": (lambda s: XGBClassifier(n_estimators=200, learning_rate=0.1, n_jobs=1, random_state=s),
            {"clf__max_depth": [2, 3]}),
}
ALL_CLF = ("SVM", "DT", "RF", "XGB")


def fit_classifier(name, X_tr, y_tr, seed, scoring):
    make, grid = CLF_GRIDS[name]
    pipe = Pipeline([("sc", StandardScaler()), ("clf", make(seed))])
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=1, refit=True)
    gs.fit(X_tr, y_tr)
    return gs.best_estimator_, gs.best_params_


def scores_of(model, X):
    clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if hasattr(clf, "predict_proba") and not isinstance(clf, SVC):
        return model.predict_proba(X)
    d = model.decision_function(X)
    if d.ndim == 1:
        return d
    e = np.exp(d - d.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def clf_metrics(y, pred, score, n_cls):
    m = dict(acc=accuracy_score(y, pred), bacc=balanced_accuracy_score(y, pred),
             mcc=matthews_corrcoef(y, pred))
    if n_cls == 2:
        m.update(prec=precision_score(y, pred, zero_division=0),
                 rec=recall_score(y, pred, zero_division=0),
                 f1=f1_score(y, pred, zero_division=0))
        s = score[:, 1] if np.ndim(score) == 2 else score
        try:
            m["auroc"] = roc_auc_score(y, s)
            m["auprc"] = average_precision_score(y, s)
            m["auprc_neg"] = average_precision_score(1 - y, -s)
        except ValueError:
            m["auroc"] = m["auprc"] = m["auprc_neg"] = np.nan
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        m["sens"] = tp / max(tp + fn, 1)
        m["spec"] = tn / max(tn + fp, 1)
    else:
        m.update(prec=precision_score(y, pred, average="macro", zero_division=0),
                 rec=recall_score(y, pred, average="macro", zero_division=0),
                 f1=f1_score(y, pred, average="macro", zero_division=0))
        try:
            m["auroc"] = roc_auc_score(y, score, multi_class="ovr", labels=list(range(n_cls)))
        except ValueError:
            m["auroc"] = np.nan
    m["cm"] = confusion_matrix(y, pred, labels=list(range(n_cls))).tolist()
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in m.items()}


def evaluate_features(F_tr, y_tr, F_te, y_te, seed, scoring, classifiers=ALL_CLF):
    """Fit each downstream classifier on F_tr and report train/test metrics."""
    n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
    out, models = {}, {}
    for name in classifiers:
        model, params = fit_classifier(name, F_tr, y_tr, seed, scoring)
        p_te = model.predict(F_te)
        out[name] = dict(test=clf_metrics(y_te, p_te, scores_of(model, F_te), n_cls),
                         train=clf_metrics(y_tr, model.predict(F_tr), scores_of(model, F_tr), n_cls),
                         params={k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                                 for k, v in params.items()},
                         pred=p_te.tolist())
        models[name] = model
    return out, models


def pred_from_scores(S, classes):
    """Class labels from (averaged) scores_of output."""
    S = np.asarray(S)
    if S.ndim == 1:  # binary linear SVM: decision function
        return classes[(S > 0).astype(int)]
    return classes[np.argmax(S, axis=1)]


def evaluate_ensemble(spaces, y_tr, y_te, seed, scoring, classifiers=ALL_CLF):
    """Proposed method: one model per feature space (one per MEFC run), test scores
    averaged (soft vote). spaces = [(F_tr, F_te), ...]. With one space this equals
    evaluate_features up to argmax-vs-predict ties."""
    n_cls = len(np.unique(np.concatenate([y_tr, y_te])))
    out, models = {}, {}
    for name in classifiers:
        ms, S_te, S_tr, params0 = [], [], [], None
        for F_tr, F_te in spaces:
            model, params = fit_classifier(name, F_tr, y_tr, seed, scoring)
            ms.append(model)
            S_te.append(scores_of(model, F_te))
            S_tr.append(scores_of(model, F_tr))
            params0 = params if params0 is None else params0
        classes = ms[0].classes_
        St, Sr = np.mean(S_te, axis=0), np.mean(S_tr, axis=0)
        p_te, p_tr = pred_from_scores(St, classes), pred_from_scores(Sr, classes)
        out[name] = dict(test=clf_metrics(y_te, p_te, St, n_cls), train=clf_metrics(y_tr, p_tr, Sr, n_cls),
                         params={k: (v if v is None or isinstance(v, (int, float, str)) else str(v))
                                 for k, v in params0.items()},
                         pred=p_te.tolist(), n_models=len(spaces))
        models[name] = dict(models=ms, scores_te=St, pred_te=p_te)
    return out, models


# ----------------------------------------------------------------------------
# regression
# ----------------------------------------------------------------------------
def make_regressor(name, seed, n_train):
    if name == "SVR":
        base = Pipeline([("sc", StandardScaler()), ("reg", SVR(kernel="linear"))])
        reg = TransformedTargetRegressor(regressor=base, transformer=StandardScaler())
        grid = {"regressor__reg__C": [0.01, 0.1, 1]}
        k = 3 if n_train < 60 else 5
        return GridSearchCV(reg, grid, cv=KFold(k, shuffle=True, random_state=seed),
                            scoring="neg_mean_squared_error", n_jobs=1)
    if name == "XGB":
        return XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, n_jobs=1, random_state=seed)
    raise ValueError(name)


def reg_metrics(y, pred):
    y = np.asarray(y, float)
    pred = np.asarray(pred, float)
    mse = mean_squared_error(y, pred)
    return dict(cindex=float(concordance_index(y, pred)), mse=float(mse), rmse=float(np.sqrt(mse)),
                mae=float(mean_absolute_error(y, pred)))
