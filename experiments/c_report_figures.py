# C · 최종 보고서용 그림·보조 수치 생성 (학습 없음)
# - 탐색 단계 수치는 C 결과 문서(main docs/experiments/C-xgboost.md 3.3절, C-qwen-lora.md 3.3절)의 표를 그대로 옮김
# - 혼동행렬·보정 수치는 저장된 예측 파일에서 다시 계산 (val: seorin preds/, test: preds/team/ 최종 앙상블)
# 실행: 저장소 루트에서 python experiments/c_report_figures.py  → results/c_report/
import os, io, subprocess, importlib.util, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
E = load_py('team_eval', 'eval/evaluate.py'); CLS = E.CLASSES; cid = {c: i for i, c in enumerate(CLS)}
OUT = 'results/c_report/'; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 200, 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, GRAY, GREEN, RED = '#2f6db5', '#9aa3ad', '#2e8b57', '#c0504d'

# ---------- 1. XGBoost 단계별 (C-xgboost.md 3.3절) ----------
stages = ['Style 32', '+ Regularization', '+ Function words', '+ Char SVD\n(response-only final)', '+ Question centering\n(final)']
val = [0.202, 0.227, 0.242, 0.258, 0.380]; train = [0.740, 0.644, 0.938, 0.999, 1.000]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
b = ax.bar(range(5), val, color=[GRAY] * 4 + [BLUE]); ax.plot(range(5), train, 'o--', color=RED, label='train BA')
for i, v in enumerate(val): ax.text(i, v + 0.015, f'{v:.3f}', ha='center')
ax.axhline(0.290, color=GREEN, ls=':', lw=1); ax.text(-0.45, 0.30, 'team baseline 0.290', color=GREEN, ha='left', fontsize=8)
ax.set_xticks(range(5), stages, fontsize=7.5); ax.set_ylabel('BA'); ax.set_ylim(0, 1.08); ax.legend(loc='center left', bbox_to_anchor=(0, 0.62), frameon=False)
ax.set_title('XGBoost: one change at a time (val BA bars, train BA line)'); fig.tight_layout(); fig.savefig(OUT + 'fig_xgb_stages.png'); plt.close(fig)

# ---------- 2. XGBoost 깊이·학습률 (C-xgboost.md 3.3절 그룹 1·2) ----------
cfg = ['depth 3\nlr 0.05', 'depth 3\nlr 0.1', 'depth 6\nlr 0.05', 'depth 6\nlr 0.1', 'depth 3 lr 0.05\n+ reg']
v2 = [0.202, 0.210, 0.227, 0.235, 0.227]; t2 = [0.740, 0.757, 0.963, 0.941, 0.644]
fig, ax = plt.subplots(figsize=(5.6, 3.0)); x = np.arange(5)
ax.bar(x - 0.18, t2, 0.36, color=RED, alpha=0.6, label='train BA'); ax.bar(x + 0.18, v2, 0.36, color=BLUE, label='val BA')
for i in range(5): ax.text(i + 0.18, v2[i] + 0.015, f'{v2[i]:.3f}', ha='center', fontsize=7.5); ax.text(i - 0.18, t2[i] + 0.015, f'{t2[i]:.2f}', ha='center', fontsize=7.5)
ax.set_xticks(x, cfg, fontsize=7.5); ax.set_ylim(0, 1.1); ax.set_ylabel('BA'); ax.legend(frameon=False, loc='upper right')
ax.set_title('XGBoost on 32 style features: depth 6 overfits (train-val gap)'); fig.tight_layout(); fig.savefig(OUT + 'fig_xgb_depth_lr.png'); plt.close(fig)

# ---------- 3. Qwen 설정 탐색 (C-qwen-lora.md 3.3절) ----------
ids = ['Q1\nfrozen', 'Q1b\nfrozen+center', 'Q2\nLoRA', 'Q3\n+center', 'V1\n+reg', 'V2\n+crop aug', 'V3\n+R-Drop', 'Q4\n+hier. head']
qv = [0.237, 0.437, 0.328, 0.482, 0.472, 0.470, 0.492, 0.500]; qt = [1.000, np.nan, 0.866, 0.984, 0.993, 0.950, 0.985, 0.977]
col = [GRAY, GRAY, BLUE, BLUE, RED, RED, BLUE, BLUE]
fig, ax = plt.subplots(figsize=(6.8, 3.2)); ax.bar(range(8), qv, color=col); ax.plot(range(8), qt, 'o--', color='k', ms=3, lw=0.8, label='train BA')
for i, v in enumerate(qv): ax.text(i, v + 0.015, f'{v:.3f}', ha='center', fontsize=7.5)
ax.set_xticks(range(8), ids, fontsize=7.5); ax.set_ylim(0, 1.15); ax.set_ylabel('val BA (seed 42, epoch 3)'); ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 1.08))
ax.set_title('Qwen3.5-0.8B: ablation (red = not adopted)'); fig.tight_layout(); fig.savefig(OUT + 'fig_qwen_ablation.png'); plt.close(fig)

# ---------- 4. Qwen epoch 곡선 (C-qwen-lora.md 3.3절) ----------
curves = {'Q2 LoRA (response-only)': [0.212, 0.331, 0.328], 'Q3 +center': [0.404, 0.492, 0.482], 'V3 +R-Drop': [0.422, 0.457, 0.492], 'Q4 +hier. head': [0.394, 0.523, 0.500]}
fig, ax = plt.subplots(figsize=(4.4, 3.0))
for (k, v), c in zip(curves.items(), [GRAY, BLUE, GREEN, RED]): ax.plot([1, 2, 3], v, 'o-', color=c, label=k)
ax.axvline(3, color='k', ls=':', lw=0.8); ax.text(2.95, 0.22, 'fixed\nepoch 3', ha='right', fontsize=7.5)
ax.set_xticks([1, 2, 3]); ax.set_xlabel('epoch'); ax.set_ylabel('val BA (seed 42)'); ax.legend(frameon=False, fontsize=7.5)
ax.set_title('Qwen: val BA by epoch'); fig.tight_layout(); fig.savefig(OUT + 'fig_qwen_epochs.png'); plt.close(fig)

# ---------- 5. Qwen seed 반복 (C-qwen-lora.md 3.3절) ----------
seeds = {'V3': [0.492, 0.480, 0.482], 'Q4': [0.500, 0.492, 0.518]}
fig, ax = plt.subplots(figsize=(3.8, 3.0))
for i, (k, v) in enumerate(seeds.items()):
    ax.scatter([i] * 3, v, color=[BLUE, GREEN][i], zorder=3); ax.errorbar(i + 0.15, np.mean(v), yerr=np.std(v, ddof=1), fmt='s', color='k', capsize=4)
    ax.text(i + 0.22, np.mean(v), f'{np.mean(v):.3f}±{np.std(v, ddof=1):.3f}', va='center', fontsize=8)
ax.text(0, 0.492, ' seed42', fontsize=7, va='bottom'); ax.text(1, 0.500, ' seed42', fontsize=7, va='bottom')
ax.set_xticks([0, 1], ['V3 (R-Drop)', 'Q4 (+hier. head)']); ax.set_xlim(-0.4, 1.9); ax.set_ylabel('val BA')
ax.set_title('Seed 42 alone: +0.8%p, 3-seed mean: +1.9%p', fontsize=8.5); fig.tight_layout(); fig.savefig(OUT + 'fig_qwen_seeds.png'); plt.close(fig)

# ---------- 6. 예측 파일에서 다시 계산: 혼동행렬·보조 수치 ----------
def rd(path, ids):
    df = pd.read_csv(path); P = df.set_index('id').loc[ids, CLS].to_numpy(float); return P / P.sum(1, keepdims=True)
va = pd.read_csv('data/split/val.csv').sort_values('id').reset_index(drop=True); yva = va.model.map(cid).values
S3 = [42, 43, 44]
P_xgb = np.mean([rd(f'preds/val_C_XGB_seed{s}.csv', va.id) for s in S3], 0)
P_qwen = np.mean([rd(f, va.id) for s in S3 for f in (f'preds/val_V3_rdrop_seed{s}.csv', f'preds/val_Q4_hier_seed{s}.csv')], 0)
COMP = sorted(set(E.PREFIX.values())) if hasattr(E, 'PREFIX') else E.COMPANIES
def comp_cm(y, P):
    yc, pc = E.M2C[y], E.to_company(P).argmax(1); M = np.zeros((6, 6), int)
    for a, b_ in zip(yc, pc): M[a, b_] += 1
    return M
def plot_cm(M, title, fname, labels):
    R = M / M.sum(1, keepdims=True); fig, ax = plt.subplots(figsize=(4.2, 3.6)); ax.imshow(R, cmap='Blues', vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)): ax.text(j, i, M[i, j], ha='center', va='center', fontsize=8, color='white' if R[i, j] > 0.5 else 'black')
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha='right', fontsize=8); ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title, fontsize=8.5); fig.tight_layout(); fig.savefig(OUT + fname); plt.close(fig)
names = [str(c) for c in E.COMPANIES]
plot_cm(comp_cm(yva, P_xgb), 'XGBoost (centered, 3 seeds) - val, company', 'fig_cm_company_xgb_val.png', names)
plot_cm(comp_cm(yva, P_qwen), 'Qwen V3x3+Q4x3 - val, company', 'fig_cm_company_qwen_val.png', names)

# 18개 모델 혼동행렬 (Qwen 6개, val)
cm18 = np.zeros((18, 18), int)
for a, b_ in zip(yva, P_qwen.argmax(1)): cm18[a, b_] += 1
fig, ax = plt.subplots(figsize=(6.4, 5.6)); ax.imshow(cm18 / 22, cmap='Blues', vmin=0, vmax=1)
for i in range(18):
    for j in range(18):
        if cm18[i, j]: ax.text(j, i, cm18[i, j], ha='center', va='center', fontsize=6, color='white' if cm18[i, j] > 11 else 'black')
ax.set_xticks(range(18), CLS, rotation=60, ha='right', fontsize=6.5); ax.set_yticks(range(18), CLS, fontsize=6.5)
ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title('Qwen V3x3+Q4x3 - val, 18 models (22 per class)', fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT + 'fig_cm_model_qwen_val.png'); plt.close(fig)

# 보조 수치 (보고서 본문 확인용)
rows = []
for name, Ps in [('XGB', [rd(f'preds/val_C_XGB_seed{s}.csv', va.id) for s in S3]),
                 ('Q4_hier', [rd(f'preds/val_Q4_hier_seed{s}.csv', va.id) for s in S3]),
                 ('V3_rdrop', [rd(f'preds/val_V3_rdrop_seed{s}.csv', va.id) for s in S3]),
                 ('Qwen6 (V3_s+Q4_s)', [np.mean([rd(f'preds/val_V3_rdrop_seed{s}.csv', va.id), rd(f'preds/val_Q4_hier_seed{s}.csv', va.id)], 0) for s in S3])]:
    sc = [E.score(yva, P) for P in Ps]
    rows.append({'model': name, **{k: np.mean([d[k] for d in sc]) for k in ['model_BA', 'company_BA', 'sibling_Acc', 'model_LogLoss', 'model_ECE']},
                 'model_BA_std': np.std([d['model_BA'] for d in sc], ddof=1)})
pd.DataFrame(rows).round(4).to_csv(OUT + 'c_val_seedwise_summary.csv', index=False)

# 최종 팀 앙상블(질문 묶음 상위 3개) test 개발사 혼동행렬 — 이미 1회 채점한 결과의 분석용, 선택에는 쓰지 않음
data = E.load_data('data/split/train.csv', 'data/split/val.csv', 'data/split/test.csv')
meta = data[data.split == 'test'].sort_values('id').reset_index(drop=True); yte = meta.model.map(cid).values
P_te = rd('preds/team/test_TEAM_question_group_top3.csv', meta.id)
plot_cm(comp_cm(yte, P_te), 'Team ensemble (question-group top-3) - test, company', 'fig_cm_company_team_test.png', names)

# 확률 평균 vs 순위 평균 (val, Q-13 확정 구성, seed별) — 보고서 7절 "순위 평균" 근거
CEN = {'A_RF': 'val_A_rf_d10_sub_seed{s}.csv', 'B_SVM': 'val_B_svm_combined_concat_C0.1_seed42.csv', 'C_XGB': 'val_C_XGB_seed{s}.csv',
       'D_LR': 'val_D_lr_combined_mf5000_C10.0_concat_seed{s}.csv', 'A_DeBERTa': 'deberta_centered_seeds/val_A_deberta_qb_center_lam0_seed{s}.csv',
       'B_ModernBERT': 'val_B_modernbert_lam0_ep8_qbatch_center_seed{s}.csv', 'C_Qwen': None, 'D_Fusion': 'val_D_fusion_style_centered_seed{s}.csv'}
SOL = {'A_RF': 'val_A_rf_d10_raw_seed{s}.csv', 'B_SVM': 'val_B_svm_combined_C0.1_seed42.csv', 'D_LR': 'val_D_lr_combined_mf5000_C100.0_seed{s}.csv',
       'A_DeBERTa': 'deberta_centered_seeds/val_A_deberta_qb_nocenter_lam0_seed{s}.csv', 'B_ModernBERT': 'val_B_modernbert_lam0_ep8_seed{s}.csv',
       'C_Qwen_Q2': 'val_Q2_lora_flat_seed42.csv', 'D_Fusion': 'val_D_fusion_style_seed{s}.csv'}
REF = {'A_': '87a07d7', 'D_': '87a07d7', 'B_': 'fb697b4', 'C_': 'c5bb47c'}
def gitP(m, f):
    raw = subprocess.check_output(['git', 'show', f"{REF[m[:2]]}:preds/{f}"]); df = pd.read_csv(io.BytesIO(raw))
    P = df.set_index('id').loc[va.id, CLS].to_numpy(float); return P / P.sum(1, keepdims=True)
def mP(group, m, s):
    if m == 'C_Qwen': return np.mean([gitP(m, f'val_V3_rdrop_seed{s}.csv'), gitP(m, f'val_Q4_hier_seed{s}.csv')], 0)
    return gitP(m, group[m].format(s=s))
rank = lambda P: P.argsort(1).argsort(1).astype(float)
rr = []
for track, group in [('question_group', CEN), ('response_only', SOL)]:
    for how in ['prob', 'rank']:      # prob: 확률 평균 / rank: 행마다 18개 클래스 순위로 바꿔 평균
        ba = []
        for s in S3:
            Ps = [mP(group, m, s) for m in group]
            agg = np.mean(Ps if how == 'prob' else [rank(P) for P in Ps], 0)
            ba.append(E.balanced_accuracy_score(yva, agg.argmax(1)))
        rr.append(dict(track=track, combine=how, all_avg_BA_mean=np.mean(ba), all_avg_BA_std=np.std(ba, ddof=1)))
pd.DataFrame(rr).round(4).to_csv(OUT + 'c_rank_vs_prob_val.csv', index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False)); print(pd.DataFrame(rr).round(4).to_string(index=False)); print(sorted(os.listdir(OUT)))
