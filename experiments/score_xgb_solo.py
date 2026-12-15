# C · XGBoost 응답 단독 test 채점 (팀 채점 202c2fc 이후 추가 채점, 선택·튜닝에 쓰지 않음)
# 팀 앙상블 코드와 같은 방식: seed별 BA 평균·표준편차(ddof=1), seed 파일 평균(pooled) 점수, bootstrap 95% CI
import importlib.util, numpy as np, pandas as pd
def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
E = load_py('team_eval', 'eval/evaluate.py'); CLS = E.CLASSES; cid = {c: i for i, c in enumerate(CLS)}
data = E.load_data('data/split/train.csv', 'data/split/val.csv', 'data/split/test.csv')
rows = []
for split in ['val', 'test']:
    meta = data[data.split == split].sort_values('id').reset_index(drop=True); y = meta.model.map(cid).values
    def rd(f):
        d = pd.read_csv(f); assert list(d.columns) == ['id'] + CLS and set(d.id) == set(meta.id)
        P = d.set_index('id').loc[meta.id, CLS].to_numpy(float); return P / P.sum(1, keepdims=True)
    Ps = [rd(f'preds/{split}_C_XGB_solo_seed{s}.csv') for s in [42, 43, 44]]
    sc = [E.score(y, P) for P in Ps]; P = np.mean(Ps, 0); sp = E.score(y, P)
    assert np.allclose(P, rd(f'preds/{split}_C_XGB_solo.csv'), atol=1e-6)
    ci = E.bootstrap_ci({'split': split, 'meta': meta, 'P': P[None], 'y': y})
    rows.append(dict(split=split, BA_seed_mean=np.mean([d['model_BA'] for d in sc]), BA_seed_std=np.std([d['model_BA'] for d in sc], ddof=1),
                     BA_seeds='/'.join(f"{d['model_BA']:.4f}" for d in sc), BA_pooled=sp['model_BA'],
                     BA_ci_low=ci.loc['model_BA', 'ci_low'], BA_ci_high=ci.loc['model_BA', 'ci_high'],
                     F1_pooled=sp['model_F1'], LogLoss_pooled=sp['model_LogLoss'], ECE_pooled=sp['model_ECE'], sibling_pooled=sp['sibling_Acc'],
                     company_BA_pooled=sp['company_BA'], company_BA_ci_low=ci.loc['company_BA', 'ci_low'], company_BA_ci_high=ci.loc['company_BA', 'ci_high'],
                     company_BA_argmax=sp['company_BA_argmax']))
R = pd.DataFrame(rows); pd.set_option('display.width', 250)
print(R.round(4).to_string(index=False))
R.to_csv('results/c_xgb_solo/scores_val_test.csv', index=False)
