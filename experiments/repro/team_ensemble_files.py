# [재현용 사본] experiments/team_ensemble.py와 같은 코드. 바꾼 것은 예측 파일을 git 커밋 대신
#  repro/inputs/<브랜치>/<경로> 폴더에서 읽는 부분뿐이다 (폴더 내용 = 고정 커밋의 파일, md5는 results/team_ensemble/input_manifest.csv).
#  압축 파일로 받아 git 기록이 없어도 실행된다. 실행: 저장소 최상위에서 python experiments/repro/team_ensemble_files.py [--val-only]
# C · 팀 앙상블 + test 일괄 채점 (질문함 Q-13에 고정한 후보·파일·규칙 그대로)
# - 예측 파일은 고정한 커밋에서 git으로 직접 읽는다 (main 87a07d7, hyewon fb697b4, seorin c5bb47c)
# - 먼저 val로 트랙별 최종 후보를 고른 뒤, test는 --val-only가 없을 때만 1회 연다
# 실행: 저장소 루트에서  python experiments/team_ensemble.py --val-only   (val 확인)
#                        python experiments/team_ensemble.py              (val 선택 → test 1회 채점, 결과 저장)
import sys, io, os, json, hashlib, subprocess, importlib.util, numpy as np, pandas as pd

def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
E = load_py('team_eval', 'eval/evaluate.py')
CLS = E.CLASSES; cid = {c: i for i, c in enumerate(CLS)}
REF = {'main': '87a07d7', 'hyewon': 'fb697b4', 'seorin': 'c5bb47c'}
VAL_ONLY = '--val-only' in sys.argv
S3 = [42, 43, 44]

# ---------- 파일 (Q-13 5번 표) : 모델 → seed → [(커밋, val 경로, test 경로), ...] ----------
def same(ref, d, v, t): return {s: [(ref, d + v.format(s=s), d + t.format(s=s))] for s in S3}
CENTER = {
  'A_RF':         same('main', 'preds/', 'val_A_rf_d10_sub_seed{s}.csv', 'test_A_rf_d10_sub_seed{s}.csv'),
  'B_SVM':        same('hyewon', 'preds/', 'val_B_svm_combined_concat_C0.1_seed42.csv', 'test_B_svm_combined_concat_C0.1_seed42.csv'),
  'C_XGB':        same('seorin', 'preds/', 'val_C_XGB_seed{s}.csv', 'test_C_XGB_seed{s}.csv'),
  'D_LR':         same('main', 'preds/', 'val_D_lr_combined_mf5000_C10.0_concat_seed{s}.csv', 'test_D_lr_combined_mf5000_C10.0_concat_seed{s}.csv'),
  'A_DeBERTa':    same('main', 'preds/deberta_centered_seeds/', 'val_A_deberta_qb_center_lam0_seed{s}.csv', 'test_A_deberta_qb_center_lam0_seed{s}.csv'),
  'B_ModernBERT': same('hyewon', 'preds/', 'val_B_modernbert_lam0_ep8_qbatch_center_seed{s}.csv', 'test_B_modernbert_lam0_ep8_qbatch_center_seed{s}.csv'),
  'C_Qwen':       {s: [('seorin', f'preds/val_V3_rdrop_seed{s}.csv', f'preds/test_C_V3_seed{s}.csv'),
                       ('seorin', f'preds/val_Q4_hier_seed{s}.csv', f'preds/test_C_Q4_seed{s}.csv')] for s in S3},
  'D_Fusion':     same('main', 'preds/', 'val_D_fusion_style_centered_seed{s}.csv', 'test_D_fusion_style_centered_seed{s}.csv'),
}
SOLO = {
  'A_RF':         same('main', 'preds/', 'val_A_rf_d10_raw_seed{s}.csv', 'test_A_rf_d10_raw_seed{s}.csv'),
  'B_SVM':        same('hyewon', 'preds/', 'val_B_svm_combined_C0.1_seed42.csv', 'test_B_svm_combined_C0.1_seed42.csv'),
  'D_LR':         same('main', 'preds/', 'val_D_lr_combined_mf5000_C100.0_seed{s}.csv', 'test_D_lr_combined_mf5000_C100.0_seed{s}.csv'),
  'A_DeBERTa':    same('main', 'preds/deberta_centered_seeds/', 'val_A_deberta_qb_nocenter_lam0_seed{s}.csv', 'test_A_deberta_qb_nocenter_lam0_seed{s}.csv'),
  'B_ModernBERT': same('hyewon', 'preds/', 'val_B_modernbert_lam0_ep8_seed{s}.csv', 'test_B_modernbert_lam0_ep8_seed{s}.csv'),
  'C_Qwen_Q2':    same('seorin', 'preds/', 'val_Q2_lora_flat_seed42.csv', 'test_C_Q2.csv'),
  'D_Fusion':     same('main', 'preds/', 'val_D_fusion_style_seed{s}.csv', 'test_D_fusion_style_seed{s}.csv'),
}
TRACKS = {
  'question_group': (CENTER, {'classic_avg': ['A_RF', 'B_SVM', 'C_XGB', 'D_LR'], 'deep_avg': ['A_DeBERTa', 'B_ModernBERT', 'C_Qwen', 'D_Fusion']}),
  'response_only':  (SOLO,   {'classic_avg': ['A_RF', 'B_SVM', 'D_LR'], 'deep_avg': ['A_DeBERTa', 'B_ModernBERT', 'C_Qwen_Q2', 'D_Fusion']}),
}

# ---------- 읽기 ----------
manifest, cache = [], {}
def blob(ref, path):
    key = (ref, path)
    if key not in cache:
        raw = open(f'repro/inputs/{ref}/{path}', 'rb').read()
        cache[key] = raw; manifest.append(dict(branch=ref, commit=REF[ref], path=path, md5=hashlib.md5(raw).hexdigest()))
    return cache[key]
def read(ref, path, ids):
    df = pd.read_csv(io.BytesIO(blob(ref, path)))
    assert list(df.columns) == ['id'] + CLS, f'{path}: 컬럼'
    assert df.id.is_unique and set(df.id) == set(ids), f'{path}: id 불일치'
    P = df.set_index('id').loc[ids, CLS].to_numpy(float)
    assert np.isfinite(P).all() and (P >= 0).all() and np.allclose(P.sum(1), 1, atol=1e-3), f'{path}: 확률'
    return P / P.sum(1, keepdims=True)

va = pd.read_csv('data/split/val.csv').sort_values('id').reset_index(drop=True); yva = va.model.map(cid).values
te_ids = pd.read_csv(io.BytesIO(blob('seorin', 'preds/test_nolabel.csv'))).id.sort_values().values   # 정답 없는 test id

def model_P(files, s, split, ids):          # 모델 하나의 seed s 확률 (Qwen은 V3_s + Q4_s 평균)
    return np.mean([read(r, v if split == 'val' else t, ids) for r, v, t in files[s]], 0)
def cand_P(group, mem, s, split, ids): return np.mean([model_P(group[m], s, split, ids) for m in mem], 0)
def pooled_P(group, mem, split, ids):     # 최종 예측: 모델마다 seed 파일 전부 평균 → 모델끼리 같은 무게 평균
    out = []
    for m in mem:
        fs = {(r, v, t) for s in S3 for r, v, t in group[m][s]}
        out.append(np.mean([read(r, v if split == 'val' else t, ids) for r, v, t in sorted(fs)], 0))
    return np.mean(out, 0)
def stats(group, mem, split, ids, y):
    sc = [E.score(y, cand_P(group, mem, s, split, ids)) for s in S3]
    return dict(BA_seed_mean=np.mean([d['model_BA'] for d in sc]), BA_seed_std=np.std([d['model_BA'] for d in sc], ddof=1),
                LogLoss_seed_mean=np.mean([d['model_LogLoss'] for d in sc]))

# ---------- 1) val: 트랙별 후보와 선택 (Q-13 3·4번) ----------
plan, val_rows = {}, []
for track, (group, fixed) in TRACKS.items():
    for split_ids in [te_ids]: [model_P(group[m], s, 'test', split_ids) for m in group for s in S3]   # test 형식 검사 (정답 안 씀)
    indiv = {m: stats(group, [m], 'val', va.id.values, yva) for m in group}
    top3 = sorted(indiv, key=lambda m: -indiv[m]['BA_seed_mean'])[:3]
    cands = {m: [m] for m in group} | fixed | {'all_avg': list(group), 'top3': top3}
    rows = []
    for c, mem in cands.items():
        st = stats(group, mem, 'val', va.id.values, yva); sp = E.score(yva, pooled_P(group, mem, 'val', va.id.values))
        rows.append(dict(track=track, candidate=c, members='+'.join(mem), **st, BA_pooled=sp['model_BA'], company_BA_pooled=sp['company_BA'],
                         sibling_pooled=sp['sibling_Acc'], LogLoss_pooled=sp['model_LogLoss'], ECE_pooled=sp['model_ECE']))
    R = pd.DataFrame(rows).sort_values('BA_seed_mean', ascending=False).reset_index(drop=True)
    top = R.iloc[0]; near = R[top.BA_seed_mean - R.BA_seed_mean <= top.BA_seed_std]
    chosen = near.sort_values('LogLoss_seed_mean').iloc[0].candidate
    R['selected'] = R.candidate == chosen; val_rows.append(R)
    plan[track] = dict(candidates={c: m for c, m in cands.items()}, selected=chosen, members=cands[chosen],
                       rule_top=top.candidate, within_std=list(near.candidate))
V = pd.concat(val_rows, ignore_index=True)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print('### val (seed별 앙상블 평균 ± 표준편차, pooled = seed 파일 전부 합친 최종 예측)')
print(V[['track', 'candidate', 'BA_seed_mean', 'BA_seed_std', 'LogLoss_seed_mean', 'BA_pooled', 'selected']].round(4).to_string(index=False))
for t, p in plan.items(): print(f'[{t}] 1위 {p["rule_top"]} · 표준편차 이내 {p["within_std"]} → 선택 {p["selected"]} = {p["members"]}')
print(f'test 예측 파일 형식 검사 통과 · 읽은 파일 {len(manifest)}개')
if VAL_ONLY: sys.exit(0)

# ---------- 2) test 1회 채점 (후보 전체를 한 번에) ----------
data = E.load_data('data/split/train.csv', 'data/split/val.csv', 'data/split/test.csv')
meta = data[data.split == 'test'].sort_values('id').reset_index(drop=True)
assert (meta.id.values == te_ids).all()
yte = meta.model.map(cid).values
test_rows = []
for track, (group, _) in TRACKS.items():
    for c, mem in plan[track]['candidates'].items():
        st = stats(group, mem, 'test', te_ids, yte); P = pooled_P(group, mem, 'test', te_ids); sp = E.score(yte, P)
        ci = E.bootstrap_ci({'split': 'test', 'meta': meta, 'P': P[None], 'y': yte})
        test_rows.append(dict(track=track, candidate=c, members='+'.join(mem), selected=c == plan[track]['selected'], **st,
                              BA_pooled=sp['model_BA'], BA_ci_low=ci.loc['model_BA', 'ci_low'], BA_ci_high=ci.loc['model_BA', 'ci_high'],
                              Acc_pooled=sp['model_Acc'], F1_pooled=sp['model_F1'], company_BA_pooled=sp['company_BA'],
                              company_BA_ci_low=ci.loc['company_BA', 'ci_low'], company_BA_ci_high=ci.loc['company_BA', 'ci_high'],
                              sibling_pooled=sp['sibling_Acc'], LogLoss_pooled=sp['model_LogLoss'], ECE_pooled=sp['model_ECE']))
T = pd.DataFrame(test_rows)
print('\n### test (1회 채점)')
print(T[['track', 'candidate', 'BA_seed_mean', 'BA_seed_std', 'BA_pooled', 'BA_ci_low', 'BA_ci_high', 'company_BA_pooled', 'sibling_pooled', 'selected']].round(4).to_string(index=False))

# ---------- 3) 저장 ----------
OUT = 'results/team_ensemble/'; os.makedirs(OUT, exist_ok=True); os.makedirs('preds/team', exist_ok=True)
V.to_csv(OUT + 'val_candidates.csv', index=False); T.to_csv(OUT + 'test_candidates.csv', index=False)
pd.DataFrame(manifest).to_csv(OUT + 'input_manifest.csv', index=False)
json.dump(dict(refs=REF, plan=plan), open(OUT + 'selection.json', 'w'), ensure_ascii=False, indent=1)
for track, (group, _) in TRACKS.items():
    mem = plan[track]['members']
    for split, ids in [('val', va.id.values), ('test', te_ids)]:
        o = pd.DataFrame(pooled_P(group, mem, split, ids), columns=CLS); o.insert(0, 'id', ids)
        o.to_csv(f'preds/team/{split}_TEAM_{track}_{plan[track]["selected"]}.csv', index=False)
print('저장:', sorted(os.listdir(OUT)), sorted(os.listdir('preds/team')))
