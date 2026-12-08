"""Regenera as figuras SHAP com rótulos em português (mesma divisão e hiperparâmetros do experimento)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

OUT = Path(sys.argv[1])
SEED = 42
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10})
R = json.load(open(OUT / 'resultados.json', encoding='utf-8'))
dados = pd.read_csv(OUT / 'dataset_modelagem.csv')
dados['ritmo_treinos_longos'] = dados.ritmo_treinos_longos.fillna(dados.ritmo_medio)
dados['razao_polimento'] = dados.razao_polimento.fillna(0)
NUM = ['majors_anteriores', 'vol_sem_medio', 'vol_sem_max', 'vol_sem_dp', 'vol_4_semanas_finais',
       'razao_polimento', 'treinos_por_semana', 'semanas_sem_treino', 'ritmo_medio',
       'ritmo_treinos_longos', 'ritmo_mais_rapido_10km', 'maior_treino_km', 'treinos_30km_ou_mais']
CAT = ['genero', 'faixa_etaria']
X, y, g = dados[NUM + CAT], dados.tempo_min.values, dados.athlete.values
idx_tr, idx_te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, g))
hp = R['hiperparametros']['Random Forest']
pipe = Pipeline([('pre', ColumnTransformer([('num', 'passthrough', NUM), ('cat', OneHotEncoder(drop='first'), CAT)])),
                 ('m', RandomForestRegressor(random_state=SEED, n_jobs=-1, **hp))]).fit(X.iloc[idx_tr], y[idx_tr])
from sklearn.metrics import mean_absolute_error
print('MAE teste (conferência):', round(mean_absolute_error(y[idx_te], pipe.predict(X.iloc[idx_te])), 3))

Xte_t = pipe.named_steps['pre'].transform(X.iloc[idx_te])
nomes = NUM + list(pipe.named_steps['pre'].named_transformers_['cat'].get_feature_names_out(CAT))
amostra = Xte_t[np.random.RandomState(SEED).choice(len(Xte_t), min(2000, len(Xte_t)), replace=False)]
sv = shap.TreeExplainer(pipe.named_steps['m']).shap_values(amostra)
ROT = {'ritmo_medio': 'Ritmo médio (min/km)', 'ritmo_treinos_longos': 'Ritmo em treinos longos',
       'ritmo_mais_rapido_10km': 'Ritmo mais rápido (≥10 km)', 'vol_sem_medio': 'Volume semanal médio',
       'vol_sem_max': 'Volume semanal máximo', 'vol_sem_dp': 'Variabilidade do volume',
       'vol_4_semanas_finais': 'Volume nas 4 semanas finais', 'razao_polimento': 'Razão de polimento',
       'treinos_por_semana': 'Treinos por semana', 'semanas_sem_treino': 'Semanas sem treino',
       'maior_treino_km': 'Maior treino (km)', 'treinos_30km_ou_mais': 'Treinos ≥ 30 km',
       'majors_anteriores': 'Majors anteriores', 'genero_M': 'Gênero masculino',
       'faixa_etaria_35 - 54': 'Faixa 35–54 anos', 'faixa_etaria_55 +': 'Faixa 55+ anos'}
nomes_pt = [ROT.get(n, n) for n in nomes]

shap.summary_plot(sv, amostra, feature_names=nomes_pt, show=False, max_display=12)
fig = plt.gcf()
fig.axes[0].set_xlabel('Valor SHAP (impacto na previsão do tempo, em minutos)')
cb = fig.axes[-1]
cb.set_ylabel('Valor do atributo')
cb.set_yticklabels(['Baixo', 'Alto'])
fig.savefig(OUT / 'fig_shap_summary.png', dpi=200, bbox_inches='tight'); plt.close('all')

i = nomes.index('ritmo_mais_rapido_10km')
shap.dependence_plot(i, sv, amostra, feature_names=nomes_pt, show=False, interaction_index=None)
ax = plt.gca()
ax.set_xlabel('Ritmo do treino mais rápido com 10 km ou mais (min/km)')
ax.set_ylabel('Valor SHAP (minutos)')
plt.savefig(OUT / 'fig_shap_dependencia.png', dpi=200, bbox_inches='tight'); plt.close('all')
print('ok')
