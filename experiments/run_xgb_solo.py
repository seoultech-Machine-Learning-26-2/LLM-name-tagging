# C · XGBoost 응답 단독(질문 중심화 없음) val·test 예측 저장
# - 설정은 docs/experiments/C-xgboost.md 3.3절 그룹 3 "+ 기능어 + 문자 SVD (응답 단독 최종)"과 같다
#   (Kaggle 셀 B의 XGBoost 코드와 같고, 마지막 질문 중심화 한 줄만 없다)
# - 변환기(문체·TF-IDF·SVD)는 train에만 fit, 조기 종료는 기존과 같이 val mlogloss
# - test는 정답 열을 읽자마자 버리고 예측만 저장한다 (채점하지 않음)
# 실행: 저장소 루트에서  python experiments/run_xgb_solo.py
import os, re, sys, time, importlib.util, numpy as np, pandas as pd, xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD

def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
E = load_py('team_eval', 'eval/evaluate.py')
SM = load_py('stylometry', 'features/stylometry.py')
CLS = E.CLASSES; cid = {c: i for i, c in enumerate(CLS)}
OUT = 'preds/'; S3 = [42, 43, 44]

tr = pd.read_csv('data/split/train.csv')
va = pd.read_csv('data/split/val.csv').sort_values('id').reset_index(drop=True)
te = pd.read_csv('data/split/test.csv')
te = te.drop(columns=[c for c in ['model'] if c in te.columns]).sort_values('id').reset_index(drop=True)
assert len(tr) == 1889 and len(va) == 396 and len(te) == 414
ytr, yva = tr.model.map(cid).values, va.model.map(cid).values

FW = "the a an and or but if of to in on at by for with from as that which who this these those it its is are was were be been being have has had do does not no can could would should may might will shall must very more most also just only even such so than then there here what when where why how all any each every some many much both either neither one two first however therefore thus moreover yet still often perhaps rather quite into onto through across between among within without beyond about".split()
st = SM.StylometricTransformer().fit(tr.text)
cvec = CountVectorizer(vocabulary=FW, token_pattern=r"\b\w+\b")
tf = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), lowercase=False, min_df=2, max_features=30000, sublinear_tf=True).fit(tr.text)
svd = TruncatedSVD(100, random_state=42).fit(tf.transform(tr.text))
def xfeat(df):                                                       # 응답 하나만 보고 만드는 특징 (중심화 없음)
    T = df.text
    A = pd.DataFrame(st.transform(T), columns=st.get_feature_names_out())
    n = np.array([max(len(re.findall(r'\b\w+\b', t)), 1) for t in T])[:, None]
    F_ = pd.DataFrame(cvec.transform(T).toarray() / n, columns=['fw_' + w for w in FW])
    S = pd.DataFrame(svd.transform(tf.transform(T)), columns=[f'svd{i}' for i in range(100)])
    return pd.concat([A, F_, S], axis=1)
Xtr, Xva, Xte = xfeat(tr), xfeat(va), xfeat(te)
print('특징 수', Xtr.shape[1])

def save(P, df, fname):
    o = pd.DataFrame(P, columns=CLS); o.insert(0, 'id', df.id.values); o.to_csv(OUT + fname, index=False)

PV, PT, rows = [], [], []
for s in S3:
    t0 = time.time()
    m = xgb.XGBClassifier(objective='multi:softprob', n_estimators=3000, max_depth=3, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=5, reg_lambda=10, early_stopping_rounds=50,
                          eval_metric='mlogloss', n_jobs=4, tree_method='hist', random_state=s)
    m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    pv = m.predict_proba(Xva).astype(float); pt = m.predict_proba(Xte).astype(float)
    pv /= pv.sum(1, keepdims=True); pt /= pt.sum(1, keepdims=True)
    save(pv, va, f'val_C_XGB_solo_seed{s}.csv'); save(pt, te, f'test_C_XGB_solo_seed{s}.csv')
    PV.append(pv); PT.append(pt)
    r = E.score(yva, pv); rows.append(dict(seed=s, trees=m.best_iteration, sec=round(time.time() - t0, 1), **r))
    print(f'seed {s} trees {m.best_iteration} val model_BA {r["model_BA"]:.4f}', flush=True)

Pv, Pt = np.mean(PV, 0), np.mean(PT, 0)
save(Pv, va, 'val_C_XGB_solo.csv'); save(Pt, te, 'test_C_XGB_solo.csv')
df = pd.DataFrame(rows)
print(df.round(4).to_string(index=False))
print(f'val model_BA seed 평균 {df.model_BA.mean():.4f} ± {df.model_BA.std(ddof=0):.4f}')
print('val seed 3개 확률 평균:', {k: round(float(v), 4) for k, v in E.score(yva, Pv).items()})
print('versions: python', sys.version.split()[0], '| xgboost', xgb.__version__, '| numpy', np.__version__, '| pandas', pd.__version__,
      '| sklearn', __import__('sklearn').__version__, '| scipy', __import__('scipy').__version__)
