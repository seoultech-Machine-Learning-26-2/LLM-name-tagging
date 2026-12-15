# C · 최종 보고서용 그림 (v2, 스타일 통일판) — 학습 없음
# - 탐색 단계 수치는 C 결과 문서(main docs/experiments/C-xgboost.md 3.3절, C-qwen-lora.md 3.3절)의 표를 그대로 옮김
# - XGBoost 두 조건 비교·혼동행렬은 저장된 예측 파일에서 다시 계산
# - 8개 모델 중심화 비교의 다른 팀원 값은 보고서 6절 표(val: seed별 BA 평균, test: 팀 채점 seed 확률 평균 예측)를 옮김
# 실행: 저장소 루트에서 python experiments/c_report_figures_v2.py  → results/c_report_v2/
import os, importlib.util, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

def load_py(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
E = load_py('team_eval', 'eval/evaluate.py'); CLS = E.CLASSES; cid = {c: i for i, c in enumerate(CLS)}
OUT = 'results/c_report_v2/'; os.makedirs(OUT, exist_ok=True)

# ---------- 공통 스타일 ----------
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'      # 범주형 1~4번 (고정 순서)
LIGHT = '#b6d5f8'                                                             # 파랑 계열 연한 단계 (참고·미채택 강조 낮춤)
MUTED = '#c9c9c9'                                                             # 미채택
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'figure.dpi': 110, 'savefig.dpi': 220, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.08,
    'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': TXT,
    'axes.edgecolor': GRID, 'axes.labelcolor': TXT2, 'axes.titlesize': 10.5, 'axes.titleweight': 'semibold',
    'axes.titlelocation': 'left', 'axes.titlepad': 24, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.spines.left': False, 'axes.grid': True, 'axes.axisbelow': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
    'xtick.color': TXT2, 'ytick.color': TXT2, 'xtick.major.size': 0, 'ytick.major.size': 0,
    'legend.frameon': False, 'legend.fontsize': 8.5, 'lines.linewidth': 2, 'lines.solid_capstyle': 'round'})

def finish(ax, ylabel=None, ylim=(0, 1), ygrid=True):
    ax.grid(axis='x', visible=False); ax.grid(axis='y', visible=ygrid)
    if ylim: ax.set_ylim(*ylim)
    if ylabel: ax.set_ylabel(ylabel)
def subtitle(ax, s): ax.text(0, 1.025, s, transform=ax.transAxes, fontsize=8, color=TXT2, va='bottom')
def refline(ax, y, label, x_text=None):
    ax.axhline(y, color=TXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    xt = ax.get_xlim()[1] if x_text is None else x_text
    ax.text(xt, y + 0.012, label, ha='right', va='bottom', fontsize=7.5, color=TXT2)
def bars(ax, x, v, color, width=0.56, labels=True, fmt='{:.3f}', **kw):
    b = ax.bar(x, v, width, color=color, edgecolor='white', linewidth=1.5, zorder=2, **kw)
    if labels:
        for xi, vi in zip(np.atleast_1d(x), np.atleast_1d(v)):
            if not np.isnan(vi): ax.text(xi, vi + 0.012, fmt.format(vi), ha='center', va='bottom', fontsize=7.8, color=TXT)
    return b
def save(fig, name): fig.savefig(OUT + name, facecolor='white'); plt.close(fig); print('saved', name)

# ---------- 1. XGBoost 단계별 ----------
stages = ['Style 32', '+ Regular-\nization', '+ Function\nwords', '+ Char n-gram\nSVD\n(response-only\nfinal)', '+ Question\ncentering\n(question-group\nfinal)']
val = np.array([0.202, 0.227, 0.242, 0.258, 0.380]); train = [0.740, 0.644, 0.938, 0.999, 1.000]
fig, ax = plt.subplots(figsize=(6.8, 3.6))
bars(ax, range(5), val, [LIGHT, LIGHT, LIGHT, BLUE, BLUE])
ax.plot(range(5), train, color=ORANGE, marker='o', ms=6, mec='white', mew=1.5, zorder=3)
ax.text(4.32, train[-1], 'train BA', va='center', fontsize=7.8, color=TXT2)
ax.set_xlim(-0.6, 4.9); refline(ax, 0.290, 'team baseline 0.290', x_text=2.35)
ax.annotate('', xy=(3.72, 0.40), xytext=(3.2, 0.31), arrowprops=dict(arrowstyle='->', color=TXT2, lw=1, connectionstyle='arc3,rad=-0.3'))
ax.text(3.45, 0.47, '+12.2%p', ha='center', fontsize=8.5, color=TXT, weight='semibold')
ax.set_xticks(range(5), stages, fontsize=8)
for t, s in zip(ax.get_xticklabels(), ['', '', '', 'response-only\nfinal', 'question-group\nfinal']): pass
finish(ax, 'Balanced accuracy', (0, 1.08)); ax.set_title('XGBoost: val BA as one change is added at a time')
subtitle(ax, 'Bars: val BA (dark = adopted final settings)   Line: train BA')
save(fig, 'fig_c01_xgb_stages.png')

# ---------- 2. XGBoost 깊이·학습률 ----------
cfg = ['depth 3\nlr 0.05', 'depth 3\nlr 0.1', 'depth 6\nlr 0.05', 'depth 6\nlr 0.1', 'depth 3, lr 0.05\n+ regularization']
v2 = np.array([0.202, 0.210, 0.227, 0.235, 0.227]); t2 = np.array([0.740, 0.757, 0.963, 0.941, 0.644])
fig, ax = plt.subplots(figsize=(6.4, 3.5)); x = np.arange(5)
bars(ax, x - 0.17, t2, ORANGE, 0.32, fmt='{:.2f}'); bars(ax, x + 0.17, v2, BLUE, 0.32)
ax.set_xticks(x, cfg, fontsize=8); finish(ax, 'Balanced accuracy', (0, 1.1))
ax.legend(handles=[Patch(color=ORANGE, label='train BA'), Patch(color=BLUE, label='val BA')], loc='upper left', ncol=2, bbox_to_anchor=(0, 1.0))
ax.set_title('XGBoost on 32 style features: depth 6 widens the train-val gap')
subtitle(ax, 'val BA rises by at most 0.03 while train BA reaches 0.94-0.96; depth 3 + regularization kept')
save(fig, 'fig_c02_xgb_depth_lr.png')

# ---------- 3. XGBoost 응답 단독 vs 질문 묶음 (val·test) ----------
def rd(path, ids):
    df = pd.read_csv(path); P = df.set_index('id').loc[ids, CLS].to_numpy(float); return P / P.sum(1, keepdims=True)
data = E.load_data('data/split/train.csv', 'data/split/val.csv', 'data/split/test.csv')
S3 = [42, 43, 44]; res = {}
for split in ['val', 'test']:
    meta = data[data.split == split].sort_values('id').reset_index(drop=True); y = meta.model.map(cid).values
    for cond, pat in [('solo', 'preds/{sp}_C_XGB_solo_seed{s}.csv'), ('center', 'preds/{sp}_C_XGB_seed{s}.csv')]:
        Ps = [rd(pat.format(sp=split, s=s), meta.id) for s in S3]; P = np.mean(Ps, 0)
        ci = E.bootstrap_ci({'split': split, 'meta': meta, 'P': P[None], 'y': y})
        res[(split, cond)] = dict(seed_mean=np.mean([E.score(y, p)['model_BA'] for p in Ps]),
                                  seed_sd=np.std([E.score(y, p)['model_BA'] for p in Ps], ddof=1),
                                  pooled=E.score(y, P)['model_BA'], lo=ci.loc['model_BA', 'ci_low'], hi=ci.loc['model_BA', 'ci_high'],
                                  company=E.score(y, P)['company_BA'], y=y, P=P)
pd.DataFrame([{'split': k[0], 'condition': k[1], **{a: b for a, b in v.items() if a not in ('y', 'P')}} for k, v in res.items()]).round(4) \
  .to_csv(OUT + 'c_xgb_conditions.csv', index=False)
fig, ax = plt.subplots(figsize=(5.2, 3.6)); x = np.array([0, 1])
for off, cond, col in [(-0.17, 'solo', ORANGE), (0.17, 'center', BLUE)]:
    v = [res[('val', cond)]['seed_mean'], res[('test', cond)]['pooled']]
    bars(ax, x + off, v, col, 0.32)
    ax.errorbar(x[0] + off, v[0], yerr=res[('val', cond)]['seed_sd'], color=TXT, lw=1, capsize=3, zorder=4)
    ax.errorbar(x[1] + off, v[1], yerr=[[v[1] - res[('test', cond)]['lo']], [res[('test', cond)]['hi'] - v[1]]], color=TXT, lw=1, capsize=3, zorder=4)
ax.set_xticks(x, ['Validation\n(mean of 3 seeds, ±SD)', 'Test\n(3-seed averaged prediction, 95% CI)'], fontsize=8)
ax.set_xlim(-0.6, 1.6); refline(ax, 1 / 18, 'chance 0.056', x_text=1.58)
finish(ax, 'Balanced accuracy (18 models)', (0, 0.55))
ax.legend(handles=[Patch(color=ORANGE, label='Response-only (no centering)'), Patch(color=BLUE, label='Question-group (centering)')], loc='upper left')
ax.set_title('XGBoost: response-only vs question-group')
subtitle(ax, 'Same features and hyperparameters; only question centering differs')
save(fig, 'fig_c03_xgb_conditions.png')

# ---------- 4. XGBoost 특징 묶음별 중요도 (C-xgboost.md 4.2절, gain 비율 seed 3개 평균) ----------
grp = ['Char n-gram SVD (100)', 'Function words (99)', 'Style features (32)']; g = [0.496, 0.339, 0.166]
fig, ax = plt.subplots(figsize=(5.4, 2.2))
ax.barh(range(3)[::-1], g, 0.5, color=BLUE, edgecolor='white', zorder=2)
for i, v in zip(range(3)[::-1], g): ax.text(v + 0.01, i, f'{v:.3f}', va='center', fontsize=8)
ax.set_yticks(range(3)[::-1], grp); ax.set_xlim(0, 0.6); ax.grid(axis='y', visible=False); ax.set_xlabel('Share of total gain')
ax.set_title('XGBoost (final): importance by feature group'); subtitle(ax, 'gain share, mean of 3 seeds; correlated features split importance')
save(fig, 'fig_c04_xgb_importance.png')

# ---------- 5. Qwen 설정 탐색 ----------
ids = ['Q1\nfrozen', 'Q1b\nfrozen\n+center', 'Q2\nLoRA', 'Q3\n+center', 'V1\n+stronger\nreg.', 'V2\n+crop\naug.', 'V3\n+R-Drop', 'Q4\n+hier.\nhead']
qv = np.array([0.237, 0.437, 0.328, 0.482, 0.472, 0.470, 0.492, 0.500]); qt = [1.000, np.nan, 0.866, 0.984, 0.993, 0.950, 0.985, 0.977]
col = [LIGHT, LIGHT, BLUE, BLUE, MUTED, MUTED, BLUE, BLUE]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
bars(ax, range(8), qv, col)
ax.plot(range(8), qt, color=ORANGE, marker='o', ms=6, mec='white', mew=1.5, zorder=3, lw=0, label='train BA')
ax.set_xticks(range(8), ids, fontsize=7.8); finish(ax, 'val BA (seed 42, epoch 3)', (0, 1.12))
ax.annotate('+15.4%p', xy=(3, 0.482), xytext=(2.5, 0.66), ha='center', fontsize=8.5, weight='semibold',
            arrowprops=dict(arrowstyle='->', color=TXT2, lw=1))
ax.legend(handles=[Patch(color=BLUE, label='adopted'), Patch(color=MUTED, label='not adopted'), Patch(color=LIGHT, label='reference'),
                   Line2D([], [], color=ORANGE, marker='o', lw=0, mec='white', label='train BA')], ncol=4, loc='upper left', bbox_to_anchor=(0, 1.0))
ax.set_title('Qwen3.5-0.8B + LoRA: one change at a time'); subtitle(ax, 'Q2 = response-only final; Q3 onward use question centering')
save(fig, 'fig_c05_qwen_ablation.png')

# ---------- 6. Qwen epoch 곡선 ----------
curves = [('Q2 LoRA', [0.212, 0.331, 0.328], BLUE), ('Q3 +center', [0.404, 0.492, 0.482], ORANGE),
          ('V3 +R-Drop', [0.422, 0.457, 0.492], AQUA), ('Q4 +hier. head', [0.394, 0.523, 0.500], YELLOW)]
fig, ax = plt.subplots(figsize=(5.2, 3.5))
ax.axvline(3, color=TXT2, lw=1.2, ls=(0, (6, 4)), zorder=1); ax.text(2.97, 0.545, 'epoch fixed at 3', ha='right', va='top', fontsize=7.5, color=TXT2)
for k, v, c in curves:
    ax.plot([1, 2, 3], v, color=c, marker='o', ms=6, mec='white', mew=1.5, zorder=3, label=k)
ends = {'Q2 LoRA': 0.328, 'Q3 +center': 0.472, 'V3 +R-Drop': 0.494, 'Q4 +hier. head': 0.512}
for k, v, c in curves: ax.text(3.08, ends[k], f'{k}  {v[-1]:.3f}', va='center', fontsize=7.6, color=TXT)
ax.set_xticks([1, 2, 3]); ax.set_xlim(0.85, 3.95); ax.set_xlabel('epoch'); finish(ax, 'val BA (seed 42)', (0.18, 0.56)); ax.grid(axis='x', visible=False)
ax.set_title('Qwen: val BA by epoch')
subtitle(ax, 'Best epoch differs by setting, so epoch was fixed instead of chosen on val')
save(fig, 'fig_c06_qwen_epochs.png')

# ---------- 7. Qwen seed 반복 ----------
seeds = {'V3 (R-Drop)': [0.492, 0.480, 0.482], 'Q4 (+hier. head)': [0.500, 0.492, 0.518]}
fig, ax = plt.subplots(figsize=(4.6, 3.4))
for i, (k, v) in enumerate(seeds.items()):
    c = [BLUE, ORANGE][i]; m, sd = np.mean(v), np.std(v, ddof=1)
    ax.plot([i - 0.22, i + 0.22], [m, m], color=TXT, lw=1.5, zorder=2)
    ax.scatter(np.full(3, i) + np.array([-0.08, 0, 0.08]), v, s=60, color=c, edgecolor='white', linewidth=1.5, zorder=3)
    ax.text(i + 0.27, m, f'mean {m:.3f}\n±{sd:.3f}', va='center', fontsize=7.8)
    ax.text(i - 0.15, v[0], 'seed 42', ha='right', va='center', fontsize=7, color=TXT2)
ax.set_xticks([0, 1], list(seeds)); ax.set_xlim(-0.5, 1.75); finish(ax, 'val BA', (0.47, 0.525)); ax.grid(axis='x', visible=False)
ax.set_title('Seed repetition changed the decision'); subtitle(ax, 'Q4 - V3: +0.8%p with seed 42 alone, +1.9%p over 3 seeds')
save(fig, 'fig_c07_qwen_seeds.png')

# ---------- 8. Qwen 결합 효과 (C-qwen-lora.md, 셀 B 출력) ----------
comb = ['V3\nseed 42', 'V3\n3 seeds', 'Q4\n3 seeds', 'V3 x3\n+ Q4 x3']; cb = np.array([0.492, 0.513, 0.518, 0.548]); ll = [1.543, 1.371, 1.336, 1.288]
fig, ax = plt.subplots(figsize=(5.0, 3.4))
bars(ax, range(4), cb, [LIGHT, BLUE, BLUE, BLUE])
for i, l in enumerate(ll): ax.text(i, 0.03, f'LogLoss\n{l:.3f}', ha='center', va='bottom', fontsize=7, color='white' if i else TXT)
ax.set_xticks(range(4), comb, fontsize=8); finish(ax, 'val BA (averaged prediction)', (0, 0.65))
ax.set_title('Qwen: averaging seeds and settings'); subtitle(ax, 'BA rises and LogLoss falls as predictions are averaged')
save(fig, 'fig_c08_qwen_combine.png')

# ---------- 9. 혼동행렬 ----------
CMAP = LinearSegmentedColormap.from_list('seqblue', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
names = [str(c) for c in E.COMPANIES]
def comp_cm(y, P):
    M = np.zeros((6, 6), int)
    for a, b_ in zip(E.M2C[y], E.to_company(P).argmax(1)): M[a, b_] += 1
    return M
def draw_cm(ax, M, labels, fs=8, show_zero=True):
    R = M / M.sum(1, keepdims=True); ax.imshow(R, cmap=CMAP, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if M[i, j] or show_zero: ax.text(j, i, M[i, j], ha='center', va='center', fontsize=fs, color='white' if R[i, j] > 0.5 else TXT)
    ax.set_xticks(range(len(labels)), labels, rotation=40, ha='right'); ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
va = data[data.split == 'val'].sort_values('id').reset_index(drop=True); yva = va.model.map(cid).values
P_qwen = np.mean([rd(f, va.id) for s in S3 for f in (f'preds/val_V3_rdrop_seed{s}.csv', f'preds/val_Q4_hier_seed{s}.csv')], 0)
fig, axs = plt.subplots(1, 3, figsize=(11.4, 3.9))
for ax, (t, y, P) in zip(axs, [('XGBoost, response-only', res[('val', 'solo')]['y'], res[('val', 'solo')]['P']),
                               ('XGBoost, question-group', res[('val', 'center')]['y'], res[('val', 'center')]['P']),
                               ('Qwen (V3 x3 + Q4 x3), question-group', yva, P_qwen)]):
    draw_cm(ax, comp_cm(y, P), names); ax.set_title(t, fontsize=9.5)
fig.suptitle('Company-level confusion on val (counts; color = row share)', x=0.01, ha='left', fontsize=10.5, weight='semibold')
fig.tight_layout(); save(fig, 'fig_c09_cm_company_val.png')
cm18 = np.zeros((18, 18), int)
for a, b_ in zip(yva, P_qwen.argmax(1)): cm18[a, b_] += 1
fig, ax = plt.subplots(figsize=(7.2, 6.4)); draw_cm(ax, cm18, CLS, fs=6.5, show_zero=False)
ax.tick_params(labelsize=7); ax.set_xticklabels(CLS, rotation=60, ha='right')
for k in np.cumsum([5, 4, 2, 5, 1]) - 0.5: ax.axhline(k, color=TXT2, lw=0.6); ax.axvline(k, color=TXT2, lw=0.6)
ax.set_title('Qwen (V3 x3 + Q4 x3): 18-model confusion on val'); subtitle(ax, '22 responses per class; lines separate companies')
save(fig, 'fig_c10_cm_model_qwen_val.png')

# ---------- 10. 8개 모델 질문 중심화 전후 (val·test) ----------
team = pd.DataFrame([  # model, solo val, center val, solo test, center test (보고서 6절 표; XGBoost는 위 계산값)
    ('Random Forest', 0.205, 0.274, 0.246, 0.338), ('Linear SVM', 0.301, 0.386, 0.314, 0.415),
    ('XGBoost', res[('val', 'solo')]['seed_mean'], res[('val', 'center')]['seed_mean'], res[('test', 'solo')]['pooled'], res[('test', 'center')]['pooled']),
    ('Logistic Regression', 0.338, 0.412, 0.333, 0.411), ('DeBERTa', 0.294, 0.400, 0.370, 0.500),
    ('ModernBERT', 0.341, 0.380, 0.374, 0.432), ('Qwen + LoRA', 0.328, 0.513, 0.377, 0.568), ('Sentence-BERT fusion', 0.275, 0.358, 0.287, 0.333)],
    columns=['model', 'solo_val', 'center_val', 'solo_test', 'center_test'])
team.round(4).to_csv(OUT + 'c_centering_8models.csv', index=False)
fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0), sharey=True)
order = team.sort_values('center_val').model.tolist(); yy = np.arange(len(order))
for ax, sp, t in zip(axs, ['val', 'test'], ['Validation (mean of seeds)', 'Test (seed-averaged prediction)']):
    d = team.set_index('model').loc[order]
    for i, (a, b_) in enumerate(zip(d[f'solo_{sp}'], d[f'center_{sp}'])):
        ax.plot([a, b_], [i, i], color=GRID, lw=3, zorder=1, solid_capstyle='round')
        ax.scatter(a, i, s=60, color=ORANGE, edgecolor='white', linewidth=1.5, zorder=3)
        ax.scatter(b_, i, s=60, color=BLUE, edgecolor='white', linewidth=1.5, zorder=3)
        ax.text(b_ + 0.012, i, f'+{(round(b_, 3) - round(a, 3)) * 100:.1f}%p', va='center', fontsize=7.6, color=TXT)
    ax.set_yticks(yy, order); ax.set_xlim(0.15, 0.66); ax.grid(axis='y', visible=False); ax.set_xlabel('Balanced accuracy (18 models)')
    ax.set_title(t, fontsize=9.5)
axs[0].legend(handles=[Line2D([], [], color=ORANGE, marker='o', lw=0, mec='white', ms=8, label='Response-only'),
                       Line2D([], [], color=BLUE, marker='o', lw=0, mec='white', ms=8, label='Question-group (centering)')],
              loc='upper left', bbox_to_anchor=(0.0, 1.13), ncol=2)
fig.suptitle('Question centering improved all 8 models on both val and test', x=0.01, ha='left', fontsize=10.5, weight='semibold')
fig.tight_layout(rect=(0, 0, 1, 0.93)); save(fig, 'fig_c11_centering_8models.png')
print(pd.read_csv(OUT + 'c_xgb_conditions.csv').to_string(index=False))

# ---------- 11. 팀 앙상블 후보별 val·test (results/team_ensemble/*_candidates.csv) ----------
vc = pd.read_csv('results/team_ensemble/val_candidates.csv'); tc = pd.read_csv('results/team_ensemble/test_candidates.csv')
cands = ['classic_avg', 'deep_avg', 'all_avg', 'top3']; clab = ['Classic avg', 'Deep avg', 'All avg', 'Top-3\n(selected)']
fig, axs = plt.subplots(1, 2, figsize=(10.2, 3.9), sharey=True, gridspec_kw={'wspace': 0.06})
for ax, tr, t in zip(axs, ['response_only', 'question_group'], ['Response-only track', 'Question-group track']):
    v = vc[vc.track == tr].set_index('candidate').loc[cands]; s_ = tc[tc.track == tr].set_index('candidate').loc[cands]
    x = np.arange(4); w = 0.38
    bars(ax, x - w / 2, v.BA_seed_mean.values, [LIGHT] * 3 + [BLUE], width=w, labels=False)
    ax.errorbar(x - w / 2, v.BA_seed_mean, yerr=v.BA_seed_std, fmt='none', ecolor=TXT2, elinewidth=1, capsize=2.5, zorder=4)
    bars(ax, x + w / 2, s_.BA_pooled.values, ['#fbc4a6'] * 3 + [ORANGE], width=w, labels=False)
    ax.errorbar(x + w / 2, s_.BA_pooled, yerr=[s_.BA_pooled - s_.BA_ci_low, s_.BA_ci_high - s_.BA_pooled], fmt='none', ecolor=TXT2, elinewidth=1, capsize=2.5, zorder=4)
    for xi in x:
        ax.text(xi - w / 2, v.BA_seed_mean.iloc[xi] + v.BA_seed_std.iloc[xi] + 0.012, f'{v.BA_seed_mean.iloc[xi]:.3f}', ha='center', va='bottom', fontsize=7.3,
                weight='semibold' if xi == 3 else 'normal')
        ax.text(xi + w / 2, s_.BA_ci_high.iloc[xi] + 0.012, f'{s_.BA_pooled.iloc[xi]:.3f}', ha='center', va='bottom', fontsize=7.3,
                weight='semibold' if xi == 3 else 'normal')
    ax.axhline(0.302, color=TXT2, lw=1.2, ls=(0, (6, 4)), zorder=1)
    ax.set_xlim(-0.6, 3.6); ax.set_xticks(x, clab); finish(ax, 'Balanced accuracy' if tr == 'response_only' else None, (0, 0.7)); ax.set_title(t, fontsize=9.5, pad=6)
fig.legend(handles=[Patch(color=BLUE, label='val: mean of 3 seeds (error bar = SD)'), Patch(color=ORANGE, label='test: scored once (error bar = question bootstrap 95% CI)'),
                    Line2D([], [], color=TXT2, lw=1.2, ls=(0, (6, 4)), label='team baseline test 0.302')],
           loc='upper left', bbox_to_anchor=(0.01, 0.95), ncol=3)
fig.suptitle('Team ensemble candidates: val selected top-3 in both tracks', x=0.01, y=1.0, ha='left', fontsize=10.5, weight='semibold')
fig.subplots_adjust(top=0.8); save(fig, 'fig_c12_ensemble_candidates.png')

# ---------- 12. test 기준 응답 단독 vs 질문 묶음 (8개 모델 + 최종 앙상블) ----------
tt = team[['model', 'solo_test', 'center_test']].copy()
tt.loc[len(tt)] = ['Top-3 ensemble', s_ro := tc[(tc.track == 'response_only') & (tc.candidate == 'top3')].BA_pooled.iloc[0],
                   tc[(tc.track == 'question_group') & (tc.candidate == 'top3')].BA_pooled.iloc[0]]
tt = tt.sort_values('center_test').reset_index(drop=True)
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, r in tt.iterrows():
    ens = r.model == 'Top-3 ensemble'
    ax.plot([r.solo_test, r.center_test], [i, i], color=GRID, lw=3, zorder=1)
    ax.scatter(r.solo_test, i, s=70 if ens else 55, color=ORANGE, edgecolor=TXT if ens else 'white', linewidth=1.5, zorder=3)
    ax.scatter(r.center_test, i, s=70 if ens else 55, color=BLUE, edgecolor=TXT if ens else 'white', linewidth=1.5, zorder=3)
    ax.text(r.center_test + 0.012, i, f'+{(round(r.center_test, 3) - round(r.solo_test, 3)) * 100:.1f}%p', va='center', fontsize=7.8,
            color=TXT, weight='semibold' if ens else 'normal')
ax.set_yticks(range(len(tt)), tt.model); [t.set_weight('semibold') for t in ax.get_yticklabels() if t.get_text() == 'Top-3 ensemble']
ax.set_xlim(0.2, 0.66); ax.grid(axis='y', visible=False); ax.set_xlabel('Test balanced accuracy (18 models)')
ax.axvline(0.302, color=TXT2, lw=1.2, ls=(0, (6, 4)), zorder=0); ax.text(0.304, -0.55, 'team baseline 0.302', fontsize=7.3, color=TXT2, va='center')
ax.set_title('Test: question-group beat response-only for every model', loc='left')
ax.legend(handles=[Line2D([], [], color=ORANGE, marker='o', lw=0, mec='white', ms=8, label='Response-only'),
                   Line2D([], [], color=BLUE, marker='o', lw=0, mec='white', ms=8, label='Question-group')], loc='upper left', bbox_to_anchor=(-0.02, 1.075), ncol=2)
ax.set_ylim(-0.9, len(tt) - 0.5)
save(fig, 'fig_c13_test_conditions.png')
