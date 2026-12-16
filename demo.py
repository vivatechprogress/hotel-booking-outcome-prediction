"""Independent portfolio demo; synthetic metrics are not the course results."""
import argparse
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, StackingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
# Order: canceled (0), completed (1), no-show (2). Illustrative costs in euros.
COST = np.array([[0,108,108],[95,0,95],[180,360,0]], dtype=float)
CLASSES = np.arange(3)

def get_data(path):
    if not path:
        X, y = make_classification(n_samples=4500, n_features=12, n_informative=8,
                                    n_classes=3, weights=[.36,.63,.01],
                                    flip_y=0, class_sep=1.2, random_state=SEED)
        df = pd.DataFrame(X)
        df.columns = [f"x{i}" for i in range(df.shape[1])]
        return df, y, list(df.columns), []
    df = pd.read_csv(path)
    target = {"Canceled":0,"Check-Out":1,"No-Show":2}
    df = df[df.reservation_status.isin(target)].copy()
    numeric = ["lead_time","stays_in_weekend_nights","stays_in_week_nights",
               "adults","children","babies","previous_cancellations",
               "previous_bookings_not_canceled"]
    categorical = ["hotel","meal","market_segment","distribution_channel",
                   "deposit_type","reserved_room_type","customer_type"]
    # Limit size to make this a quick demo and drop exact feature/target duplicates.
    df = df.drop_duplicates(subset=numeric+categorical+["reservation_status"])
    # Remove contradictory duplicate feature vectors from the demo split.
    df = df.drop_duplicates(subset=numeric+categorical, keep=False)
    if len(df)>12000:
        df, _ = train_test_split(df, train_size=12000, stratify=df.reservation_status,
                                 random_state=SEED)
    return df[numeric+categorical], df.reservation_status.map(target).to_numpy(), numeric, categorical

def preprocess(numeric, categorical):
    parts=[("num",make_pipeline(SimpleImputer(strategy="median"),StandardScaler()),numeric)]
    if categorical:
        parts.append(("cat",make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore",sparse_output=False)),categorical))
    return ColumnTransformer(parts)

def select_cost(proba):
    return (proba @ COST).argmin(axis=1)

def metrics(y, p):
    return dict(cost=round(float(COST[y,p].mean()),3),
                balanced_accuracy=round(balanced_accuracy_score(y,p),3),
                no_show_precision=round(precision_score(y,p,labels=[2],average="macro",zero_division=0),3),
                no_show_recall=round(recall_score(y,p,labels=[2],average="macro",zero_division=0),3))

def score_cost(est, X, y):
    return -float(COST[y,select_cost(est.predict_proba(X))].mean())

def oversample(X,y,share=.03):
    # Match target rare-class fraction by adding rows only from the training data.
    rare = np.flatnonzero(y==2)
    extra = max(0, int(np.ceil((share*len(y)-len(rare))/(1-share))))
    rng=np.random.default_rng(SEED)
    idx=np.r_[np.arange(len(y)),rng.choice(rare,extra,replace=True)]
    return X.iloc[idx], y[idx]

def prior_correct(proba, original, sampled):
    p=proba*(original/sampled)
    return p/p.sum(axis=1,keepdims=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--csv",help="Optional local public Hotel Booking Demand CSV")
    args=parser.parse_args()
    X,y,num,cat=get_data(args.csv)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,stratify=y,random_state=SEED)
    models = {
        "logistic":LogisticRegression(max_iter=500),
        "knn":KNeighborsClassifier(n_neighbors=7),
        "naive_bayes":GaussianNB(),
        "tree":DecisionTreeClassifier(max_depth=8,random_state=SEED),
        "forest":RandomForestClassifier(n_estimators=60,min_samples_leaf=2,n_jobs=2,random_state=SEED),
        "linear_svm":CalibratedClassifierCV(LinearSVC(dual="auto",random_state=SEED),cv=3),
        "gradient_boost":HistGradientBoostingClassifier(max_iter=60,random_state=SEED),
    }
    base=[(name,make_pipeline(preprocess(num,cat),model)) for name,model in models.items()]
    inner=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    outer=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+1)
    stack=StackingClassifier(estimators=base,final_estimator=LogisticRegression(max_iter=500),
                             cv=inner,stack_method="predict_proba")
    rows=[]
    def evaluate(name, est):
        cv=-cross_val_score(est,Xtr,ytr,cv=outer,scoring=score_cost).mean()
        est.fit(Xtr,ytr)
        rows.append({"model":name,"cv_cost":round(cv,3),**metrics(yte,select_cost(est.predict_proba(Xte)))})
    for name,est in base:
        evaluate(name,est)
    evaluate("stack",stack)
    rows.append({"model":"baseline",**metrics(yte,np.ones(len(yte),dtype=int))})
    print("DEMONSTRATION ONLY; not original benchmark")
    print(pd.DataFrame(rows).to_string(index=False))
    Xs,ys=oversample(Xtr,ytr)
    forest=make_pipeline(preprocess(num,cat),models["forest"])
    forest.fit(Xtr,ytr)
    print("RF original:",metrics(yte,select_cost(forest.predict_proba(Xte))))
    forest.fit(Xs,ys)
    probs=forest.predict_proba(Xte)
    prior=lambda labels: np.bincount(labels,minlength=3)/len(labels)
    corrected=prior_correct(probs,prior(ytr),prior(ys))
    print("RF oversampled:",metrics(yte,select_cost(probs)))
    print("RF oversampled + corrected:",metrics(yte,select_cost(corrected)))

if __name__=="__main__":
    main()
