"""Gera o fluxograma da metodologia (Figura 1 do TCC)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1])
plt.rcParams.update({'font.family': 'Arial'})
etapas = [
    ('1. Obtenção dos dados', 'Base pública Figshare\n13,3 milhões de registros (2019)'),
    ('2. Identificação das maratonas', 'Perfil do atleta + registro\nno dia da prova'),
    ('3. Engenharia de atributos', '12 semanas anteriores\n13 numéricos + 2 categóricos'),
    ('4. Divisão por atleta', '80% desenvolvimento\n20% teste'),
    ('5. Modelagem', 'Busca aleatória +\nvalidação cruzada agrupada'),
    ('6. Avaliação', 'MAE, RMSE, MAPE, R²\nteste de Wilcoxon'),
    ('7. Interpretação', 'Valores SHAP do\nmelhor modelo'),
]
fig, ax = plt.subplots(figsize=(7, 8.2))
ax.set_xlim(0, 10); ax.set_ylim(0, len(etapas) * 1.25 + 0.2); ax.axis('off')
for i, (tit, desc) in enumerate(etapas):
    y = (len(etapas) - 1 - i) * 1.25 + 0.3
    ax.add_patch(FancyBboxPatch((1, y), 8, 0.9, boxstyle='round,pad=0.02,rounding_size=0.15',
                                fc='#e8eef6', ec='#3b6ea8', lw=1.4))
    ax.text(1.3, y + 0.45, tit, va='center', ha='left', fontsize=11, fontweight='bold', color='#1f3864')
    ax.text(8.7, y + 0.45, desc, va='center', ha='right', fontsize=9.5, color='#222222')
    if i < len(etapas) - 1:
        ax.annotate('', xy=(5, y - 0.33), xytext=(5, y), arrowprops=dict(arrowstyle='-|>', color='#3b6ea8', lw=1.4))
fig.tight_layout()
fig.savefig(OUT / 'fig_metodologia.png', dpi=200, bbox_inches='tight')
print('ok')
