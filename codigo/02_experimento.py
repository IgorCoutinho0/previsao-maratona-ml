"""
TCC - Previsão do tempo de conclusão de maratonas a partir de dados de treinamento.
Experimento completo: preparação dos dados, engenharia de atributos, treinamento,
avaliação comparativa, teste estatístico e interpretação com SHAP.

Uso: py -3.13 02_experimento.py <caminho run_ww_2019_d.parquet> <pasta de saída>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from scipy.stats import wilcoxon, randint, uniform, loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

SEED = 42
DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10})
t0 = time.time()
R = {}  # resultados para o relatório

# ------------------------------------------------------------------
# 1. Carregamento
# ------------------------------------------------------------------
df = pd.read_parquet(DATA)
df = df.sort_values(['athlete', 'datetime']).reset_index(drop=True)
R['base'] = {'linhas': int(len(df)), 'atletas': int(df.athlete.nunique()),
             'registros_com_corrida': int((df.distance > 0).sum())}

# ------------------------------------------------------------------
# 2. Identificação das maratonas (World Marathon Majors 2019)
# ------------------------------------------------------------------
PROVAS = {'BOSTON': '2019-04-15', 'LONDON': '2019-04-28', 'BERLIN': '2019-09-29',
          'CHICAGO': '2019-10-13', 'NEW YORK': '2019-11-03'}
DIST_MIN, DIST_MAX = 41.8, 45.0          # tolerância ao erro de GPS
DUR_MIN, DUR_MAX = 120, 420              # 2 h a 7 h
JANELA = 84                              # 12 semanas

atl = df.drop_duplicates('athlete')[['athlete', 'gender', 'age_group', 'country', 'major']].set_index('athlete')
funil = {}
amostras = []
for cidade, data in PROVAS.items():
    data = pd.Timestamp(data)
    inscritos = atl.index[atl['major'].str.contains(f'{cidade} 2019', regex=False)]
    dia = df[(df.datetime == data) & (df.athlete.isin(inscritos))]
    ok = dia[dia.distance.between(DIST_MIN, DIST_MAX) & dia.duration.between(DUR_MIN, DUR_MAX)]
    funil[cidade] = {'atletas_com_a_prova_no_perfil': int(len(inscritos)),
                     'registro_compativel_no_dia': int(len(ok))}
    for _, r in ok.iterrows():
        amostras.append({'athlete': r.athlete, 'prova': cidade, 'data': data,
                         'dist_prova': r.distance, 'tempo_min': r.duration})
prov = pd.DataFrame(amostras)
R['funil_por_prova'] = funil

# ------------------------------------------------------------------
# 3. Engenharia de atributos (12 semanas anteriores à prova)
# ------------------------------------------------------------------
def riegel(t1, d1, d2=42.195, k=1.06):
    return t1 * (d2 / d1) ** k

grupos = dict(tuple(df.groupby('athlete')))
linhas = []
for _, s in prov.iterrows():
    h = grupos[s.athlete]
    h = h[(h.datetime < s.data) & (h.datetime >= s.data - pd.Timedelta(days=JANELA))]
    corr = h[h.distance > 0]
    semana = ((s.data - h.datetime).dt.days - 1) // 7          # 0 = semana imediatamente anterior
    vol_sem = h.groupby(semana).distance.sum().reindex(range(12), fill_value=0)
    dias_sem = h.assign(c=h.distance > 0).groupby(semana).c.sum().reindex(range(12), fill_value=0)
    longos = corr[corr.distance >= 25]
    c10 = corr[corr.distance >= 10]
    ritmo_10 = (c10.duration / c10.distance)
    rp = riegel(c10.duration, c10.distance) if len(c10) else pd.Series(dtype=float)
    a = atl.loc[s.athlete]
    anos = [int(x.strip()[-4:]) for x in a.major.split(',')]
    linhas.append({
        'athlete': s.athlete, 'prova': s.prova, 'tempo_min': s.tempo_min,
        'genero': a.gender, 'faixa_etaria': a.age_group,
        'majors_anteriores': sum(1 for y in anos if y < 2019),
        'vol_sem_medio': vol_sem.mean(),
        'vol_sem_max': vol_sem.max(),
        'vol_sem_dp': vol_sem.std(),
        'vol_4_semanas_finais': vol_sem.iloc[:4].mean(),
        'razao_polimento': (vol_sem.iloc[:2].mean() / vol_sem.mean()) if vol_sem.mean() > 0 else np.nan,
        'treinos_por_semana': dias_sem.mean(),
        'semanas_sem_treino': int((vol_sem == 0).sum()),
        'ritmo_medio': corr.duration.sum() / corr.distance.sum() if corr.distance.sum() > 0 else np.nan,
        'ritmo_treinos_longos': (longos.duration.sum() / longos.distance.sum()) if len(longos) else np.nan,
        'ritmo_mais_rapido_10km': ritmo_10.min() if len(c10) else np.nan,
        'maior_treino_km': corr.distance.max() if len(corr) else 0,
        'treinos_30km_ou_mais': int((corr.distance >= 30).sum()),
        'riegel_min': rp.min() if len(rp) else np.nan,
    })
dados = pd.DataFrame(linhas)
n_antes = len(dados)
# Critério mínimo de histórico: ao menos 24 treinos (2/semana) e um treino de 10 km ou mais
dados = dados[(dados.treinos_por_semana * 12 >= 24) & dados.ritmo_mais_rapido_10km.notna()].copy()
R['amostras'] = {'maratonas_identificadas': int(n_antes), 'apos_criterio_historico': int(len(dados)),
                 'atletas_unicos': int(dados.athlete.nunique()),
                 'por_prova': dados.prova.value_counts().to_dict(),
                 'genero': dados.genero.value_counts().to_dict(),
                 'faixa_etaria': dados.faixa_etaria.value_counts().to_dict()}
dados.to_csv(OUT / 'dataset_modelagem.csv', index=False)

NUM = ['majors_anteriores', 'vol_sem_medio', 'vol_sem_max', 'vol_sem_dp', 'vol_4_semanas_finais',
       'razao_polimento', 'treinos_por_semana', 'semanas_sem_treino', 'ritmo_medio',
       'ritmo_treinos_longos', 'ritmo_mais_rapido_10km', 'maior_treino_km', 'treinos_30km_ou_mais']
CAT = ['genero', 'faixa_etaria']
# Valores ausentes de ritmo em treinos longos (atleta sem treino >= 25 km) -> ritmo médio
dados['ritmo_treinos_longos'] = dados.ritmo_treinos_longos.fillna(dados.ritmo_medio)
dados['razao_polimento'] = dados.razao_polimento.fillna(0)

desc = dados[['tempo_min'] + NUM].describe().T[['mean', 'std', 'min', '50%', 'max']].round(2)
desc.to_csv(OUT / 'estatistica_descritiva.csv')
R['descritiva'] = desc.to_dict(orient='index')
R['correlacao_com_tempo'] = dados[NUM + ['tempo_min']].corr(method='spearman')['tempo_min'].drop('tempo_min').round(3).sort_values().to_dict()

# ------------------------------------------------------------------
# 4. Divisão treino/teste por atleta
# ------------------------------------------------------------------
X = dados[NUM + CAT]
y = dados.tempo_min.values
g = dados.athlete.values
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
idx_tr, idx_te = next(gss.split(X, y, g))
Xtr, Xte, ytr, yte, gtr = X.iloc[idx_tr], X.iloc[idx_te], y[idx_tr], y[idx_te], g[idx_tr]
R['divisao'] = {'treino': int(len(idx_tr)), 'teste': int(len(idx_te)),
                'atletas_treino': int(len(set(gtr))), 'atletas_teste': int(len(set(g[idx_te])))}

pre_escala = ColumnTransformer([('num', StandardScaler(), NUM), ('cat', OneHotEncoder(drop='first'), CAT)])
pre_arvore = ColumnTransformer([('num', 'passthrough', NUM), ('cat', OneHotEncoder(drop='first'), CAT)])
gkf = GroupKFold(n_splits=5)

modelos = {
    'Regressão Linear': (Pipeline([('pre', pre_escala), ('m', LinearRegression())]), None),
    'Random Forest': (Pipeline([('pre', pre_arvore), ('m', RandomForestRegressor(random_state=SEED, n_jobs=-1))]), {
        'm__n_estimators': randint(200, 600), 'm__max_depth': [None, 8, 12, 16, 24],
        'm__min_samples_leaf': randint(1, 20), 'm__max_features': ['sqrt', 0.5, 0.8, 1.0]}),
    'XGBoost': (Pipeline([('pre', pre_arvore), ('m', XGBRegressor(random_state=SEED, n_jobs=-1, tree_method='hist'))]), {
        'm__n_estimators': randint(200, 1000), 'm__max_depth': randint(3, 9),
        'm__learning_rate': loguniform(0.01, 0.2), 'm__subsample': uniform(0.6, 0.4),
        'm__colsample_bytree': uniform(0.6, 0.4), 'm__min_child_weight': randint(1, 15),
        'm__reg_lambda': loguniform(0.1, 10)}),
    'MLP': (Pipeline([('pre', pre_escala), ('m', MLPRegressor(random_state=SEED, max_iter=1000, early_stopping=True))]), {
        'm__hidden_layer_sizes': [(32,), (64,), (64, 32), (128, 64), (64, 64, 32)],
        'm__alpha': loguniform(1e-5, 1e-1), 'm__learning_rate_init': loguniform(1e-4, 1e-2),
        'm__activation': ['relu', 'tanh']}),
}

def metricas(y_true, y_pred):
    return {'MAE': mean_absolute_error(y_true, y_pred),
            'RMSE': float(np.sqrt(mean_squared_error(y_true, y_pred))),
            'MAPE': 100 * mean_absolute_percentage_error(y_true, y_pred),
            'R2': r2_score(y_true, y_pred)}

resultados, previsoes, cv_res, melhores_params, tempos = {}, {}, {}, {}, {}
# Baselines
dummy = DummyRegressor(strategy='mean').fit(Xtr, ytr)
previsoes['Baseline (média)'] = dummy.predict(Xte)
previsoes['Baseline (Riegel)'] = dados.riegel_min.values[idx_te]

for nome, (pipe, grade) in modelos.items():
    ti = time.time()
    if grade:
        busca = RandomizedSearchCV(pipe, grade, n_iter=25, cv=gkf, scoring='neg_mean_absolute_error',
                                   random_state=SEED, n_jobs=-1)
        busca.fit(Xtr, ytr, groups=gtr)
        est = busca.best_estimator_
        melhores_params[nome] = {k.replace('m__', ''): (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                                 for k, v in busca.best_params_.items()}
    else:
        est = pipe.fit(Xtr, ytr)
        melhores_params[nome] = {}
    cv = cross_validate(est, Xtr, ytr, groups=gtr, cv=gkf, scoring=['neg_mean_absolute_error', 'r2'], n_jobs=-1)
    cv_res[nome] = {'MAE_medio': float(-cv['test_neg_mean_absolute_error'].mean()),
                    'MAE_dp': float(cv['test_neg_mean_absolute_error'].std()),
                    'R2_medio': float(cv['test_r2'].mean()), 'R2_dp': float(cv['test_r2'].std())}
    est.fit(Xtr, ytr)
    previsoes[nome] = est.predict(Xte)
    modelos[nome] = (est, grade)
    tempos[nome] = round(time.time() - ti, 1)

for nome, p in previsoes.items():
    resultados[nome] = {k: round(float(v), 3) for k, v in metricas(yte, p).items()}
R['resultados_teste'] = resultados
R['validacao_cruzada'] = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in cv_res.items()}
R['hiperparametros'] = melhores_params
R['tempo_treino_s'] = tempos

ml = ['Regressão Linear', 'Random Forest', 'XGBoost', 'MLP']
melhor = min(ml, key=lambda n: resultados[n]['MAE'])
R['melhor_modelo'] = melhor
err = {n: np.abs(yte - p) for n, p in previsoes.items()}
R['wilcoxon_vs_melhor'] = {}
for n in previsoes:
    if n == melhor:
        continue
    st, pv = wilcoxon(err[melhor], err[n])
    R['wilcoxon_vs_melhor'][n] = {'estatistica': float(st), 'p_valor': float(pv)}
# Proporção de previsões com erro <= 5, 10 e 15 minutos
R['erro_tolerancia'] = {n: {f'<= {m} min': round(100 * float((e <= m).mean()), 1) for m in (5, 10, 15)} for n, e in err.items()}
# Erro por faixa de tempo (melhor modelo)
faixas = pd.cut(yte, [0, 180, 210, 240, 270, 300, 1000], labels=['< 3h00', '3h00-3h30', '3h30-4h00', '4h00-4h30', '4h30-5h00', '> 5h00'])
R['mae_por_faixa_melhor'] = pd.DataFrame({'f': faixas, 'e': err[melhor]}).groupby('f', observed=True).e.agg(['count', 'mean']).round(2).to_dict(orient='index')

# ------------------------------------------------------------------
# 5. Interpretabilidade (SHAP) no melhor modelo baseado em árvores
# ------------------------------------------------------------------
arv = melhor if melhor in ('Random Forest', 'XGBoost') else min(['Random Forest', 'XGBoost'], key=lambda n: resultados[n]['MAE'])
est = modelos[arv][0]
Xte_t = est.named_steps['pre'].transform(Xte)
nomes = NUM + list(est.named_steps['pre'].named_transformers_['cat'].get_feature_names_out(CAT))
amostra = Xte_t if len(Xte_t) <= 2000 else Xte_t[np.random.RandomState(SEED).choice(len(Xte_t), 2000, replace=False)]
expl = shap.TreeExplainer(est.named_steps['m'])
sv = expl.shap_values(amostra)
imp = pd.Series(np.abs(sv).mean(axis=0), index=nomes).sort_values(ascending=False)
R['shap_modelo'] = arv
R['shap_importancia'] = imp.round(3).to_dict()

ROTULOS = {'ritmo_medio': 'Ritmo médio (min/km)', 'ritmo_treinos_longos': 'Ritmo em treinos longos',
           'ritmo_mais_rapido_10km': 'Ritmo mais rápido (≥10 km)', 'vol_sem_medio': 'Volume semanal médio',
           'vol_sem_max': 'Volume semanal máximo', 'vol_sem_dp': 'Variabilidade do volume',
           'vol_4_semanas_finais': 'Volume nas 4 semanas finais', 'razao_polimento': 'Razão de polimento',
           'treinos_por_semana': 'Treinos por semana', 'semanas_sem_treino': 'Semanas sem treino',
           'maior_treino_km': 'Maior treino (km)', 'treinos_30km_ou_mais': 'Treinos ≥ 30 km',
           'majors_anteriores': 'Majors anteriores', 'genero_M': 'Gênero masculino',
           'faixa_etaria_35 - 54': 'Faixa 35–54 anos', 'faixa_etaria_55 +': 'Faixa 55+ anos'}
nomes_pt = [ROTULOS.get(n, n) for n in nomes]

plt.figure()
shap.summary_plot(sv, amostra, feature_names=nomes_pt, show=False, max_display=12)
plt.tight_layout(); plt.savefig(OUT / 'fig_shap_summary.png', dpi=200, bbox_inches='tight'); plt.close('all')

top = imp.index[0]
plt.figure()
shap.dependence_plot(nomes.index(top), sv, amostra, feature_names=nomes_pt, show=False, interaction_index=None)
plt.tight_layout(); plt.savefig(OUT / 'fig_shap_dependencia.png', dpi=200, bbox_inches='tight'); plt.close('all')

# ------------------------------------------------------------------
# 6. Figuras
# ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(dados.tempo_min / 60, bins=50, color='#3b6ea8', edgecolor='white')
ax.set_xlabel('Tempo de conclusão (horas)'); ax.set_ylabel('Número de maratonas')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'fig_distribuicao_tempos.png', dpi=200); plt.close(fig)

ordem = ['Baseline (média)', 'Baseline (Riegel)', 'Regressão Linear', 'MLP', 'Random Forest', 'XGBoost']
fig, ax = plt.subplots(figsize=(6.5, 3.6))
vals = [resultados[n]['MAE'] for n in ordem]
cores = ['#b0b0b0', '#b0b0b0'] + ['#3b6ea8'] * 4
bars = ax.barh(ordem, vals, color=cores)
ax.bar_label(bars, labels=[f'{v:.1f}' for v in vals], padding=3)
ax.set_xlabel('MAE no conjunto de teste (minutos)')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'fig_mae_modelos.png', dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(yte / 60, previsoes[melhor] / 60, s=4, alpha=0.3, color='#3b6ea8')
lim = [2, 7]
ax.plot(lim, lim, color='#c0392b', lw=1)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel('Tempo real (horas)'); ax.set_ylabel(f'Tempo previsto – {melhor} (horas)')
ax.spines[['top', 'right']].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / 'fig_real_vs_previsto.png', dpi=200); plt.close(fig)

R['tempo_total_s'] = round(time.time() - t0, 1)
R['versoes'] = {'pandas': pd.__version__, 'numpy': np.__version__, 'shap': shap.__version__,
                'sklearn': __import__('sklearn').__version__, 'xgboost': __import__('xgboost').__version__,
                'python': sys.version.split()[0]}
with open(OUT / 'resultados.json', 'w', encoding='utf-8') as f:
    json.dump(R, f, ensure_ascii=False, indent=2, default=str)
print(json.dumps(R, ensure_ascii=False, indent=2, default=str))
