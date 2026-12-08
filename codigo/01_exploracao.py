"""Etapa 1 - Exploração inicial da base de Afonseca, Watanabe e Duarte (2021)."""
import sys
import pandas as pd

caminho = sys.argv[1]
df = pd.read_parquet(caminho)
print(df.shape)
print(df.dtypes)
print(df.head(10).to_string())
print(df.describe(include='all').T.to_string())
print('Atletas:', df['athlete'].nunique())
print('Exemplos de major:', df['major'].drop_duplicates().head(15).tolist())
