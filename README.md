# Previsão do tempo de conclusão de maratonas a partir de dados de treinamento

Código-fonte e resultados do Trabalho de Conclusão de Curso **"Previsão do tempo de conclusão de maratonas a partir de dados de treinamento: uma análise comparativa de algoritmos de Machine Learning com interpretabilidade"**.

- **Autores:** Igor Gustavo Corrêa Coutinho e Diego Hernandes Correia
- **Orientador:** Prof. Dr. João Marcelo Rondina
- **Curso:** Ciência da Computação – Universidade Paulista (UNIP), São José do Rio Preto – 2026

## Objetivo

Comparar Regressão Linear, Random Forest, XGBoost e Perceptron Multicamadas (MLP) na previsão do tempo de maratona a partir das 12 semanas de treino anteriores à prova. Os modelos são comparados com dois *baselines*: a média dos tempos e a fórmula de Riegel. O melhor modelo é interpretado com valores SHAP.

## Dados

Foi usada a base pública de Afonseca, Watanabe e Duarte (2021), *A public dataset on long-distance running training in 2019 and 2020*, publicada no Figshare sob a licença CC BY 4.0: <https://doi.org/10.6084/m9.figshare.16620238>.

Baixe o arquivo `run_ww_2019_d.parquet` (154,7 MB) e coloque-o na pasta `dados/`. Ele não está neste repositório por causa do tamanho.

O arquivo `resultados/dataset_modelagem.csv` traz os atributos de cada uma das 11.854 maratonas identificadas. Ele foi derivado da base acima, sob a mesma licença.

## Como reproduzir

Ambiente usado: Python 3.13.5, Windows 11. A semente aleatória é fixa (42).

```bash
pip install -r requirements.txt
python codigo/01_exploracao.py dados/run_ww_2019_d.parquet               # exploração inicial
python codigo/02_experimento.py dados/run_ww_2019_d.parquet resultados   # identificação das provas, atributos, modelos, Wilcoxon e SHAP
python codigo/03_figuras_shap_pt.py resultados                           # figuras SHAP em português
python codigo/04_figura_metodologia.py resultados                        # fluxograma da metodologia (Figura 1)
python codigo/05_analises_complementares.py dados/run_ww_2019_d.parquet resultados  # medianas por prova e viés da fórmula de Riegel
```

## Principais resultados (conjunto de teste: 2.373 maratonas de 2.290 atletas)

| Modelo | MAE (min) | MAPE (%) | R² |
|---|---|---|---|
| *Baseline* (média) | 34,98 | 15,63 | 0,000 |
| *Baseline* (Riegel) | 20,38 | 8,26 | 0,544 |
| Regressão Linear | 15,71 | 6,76 | 0,753 |
| MLP | 14,98 | 6,44 | 0,780 |
| XGBoost | 14,72 | 6,29 | 0,783 |
| **Random Forest** | **14,65** | **6,27** | **0,783** |

- Random Forest e XGBoost não tiveram diferença estatisticamente significativa entre si (teste dos postos sinalizados de Wilcoxon, p = 0,623).
- Segundo o SHAP, os atributos mais influentes são o ritmo do treino mais rápido de 10 km ou mais e o ritmo nos treinos longos.
- A fórmula de Riegel subestimou o tempo de prova: o erro médio com sinal foi de −17,0 min.

Os valores completos estão em `resultados/resultados.json` e `resultados/analises_complementares.json`.

## Estrutura

```
codigo/       scripts do experimento, na ordem de execução
resultados/   métricas (JSON), estatística descritiva, base de modelagem e figuras
dados/        local onde fica o arquivo da base pública (não versionado)
```
