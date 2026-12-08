"""Etapa 5 - Análises complementares solicitadas na revisão do orientador.

(a) Mediana da distância registrada no dia de cada prova pelos atletas com a prova no perfil
    (análise exploratória que fundamentou a tolerância de distância, Seção 4.2).
(b) Erro médio com sinal (previsto - real) da fórmula de Riegel no conjunto de teste (Seção 5.4).
Uso: py 05_analises_complementares.py <run_ww_2019_d.parquet> <pasta resultados>
"""
import json, sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

SEED = 42
DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
PROVAS = {'BOSTON': '2019-04-15', 'LONDON': '2019-04-28', 'BERLIN': '2019-09-29',
          'CHICAGO': '2019-10-13', 'NEW YORK': '2019-11-03'}

df = pd.read_parquet(DATA, columns=['datetime', 'athlete', 'distance', 'major'])
major = df.drop_duplicates('athlete').set_index('athlete')['major']
medianas = {}
for cidade, data in PROVAS.items():
    inscritos = major.index[major.str.contains(f'{cidade} 2019', regex=False)]
    dia = df[(df.datetime == pd.Timestamp(data)) & df.athlete.isin(inscritos) & (df.distance > 0)]
    medianas[cidade] = {'mediana_km': round(float(dia.distance.median()), 2), 'n': int(len(dia))}

# mesma divisão do 02_experimento.py (dataset_modelagem.csv está na mesma ordem)
d = pd.read_csv(OUT / 'dataset_modelagem.csv')
_, idx_te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(d, d.tempo_min, d.athlete))
te = d.iloc[idx_te]
erro = te.riegel_min - te.tempo_min
riegel = {'n_teste': int(len(te)), 'MAE': round(float(erro.abs().mean()), 3),
          'erro_medio_com_sinal': round(float(erro.mean()), 2),
          'erro_mediano_com_sinal': round(float(erro.median()), 2),
          'pct_subestimou': round(float((erro < 0).mean() * 100), 1),
          'pct_superestimou': round(float((erro > 0).mean() * 100), 1)}

res = {'medianas_distancia_dia_prova': medianas, 'riegel_vies_teste': riegel}
(OUT / 'analises_complementares.json').write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')
print(json.dumps(res, indent=2, ensure_ascii=False))
