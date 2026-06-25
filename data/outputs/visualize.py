import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='husl', font_scale=1.1)
os.makedirs('outputs', exist_ok=True)

df = pd.read_csv('data/leads_data.csv')
print(f"Loaded {len(df)} records with {len(df.columns)} columns\n")

# ============================================================
#  Lead Source Analysis
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

source_counts = df['lead_source'].value_counts()
axes[0].pie(source_counts.values, labels=source_counts.index, autopct='%1.1f%%', startangle=140)
axes[0].set_title('Lead Distribution by Source')

source_score = df.groupby('lead_source')['lead_score'].mean().sort_values(ascending=True)
source_score.plot(kind='barh', ax=axes[1], color=sns.color_palette('viridis', len(source_score)))
axes[1].set_title('Average Lead Score by Source')
axes[1].set_xlabel('Average Lead Score')

sns.boxplot(data=df, x='lead_source', y='lead_score', ax=axes[2])
axes[2].set_xticklabels(axes[2].get_xticklabels(), rotation=45, ha='right')
axes[2].set_title('Lead Score Distribution by Source')
plt.tight_layout()
plt.savefig('outputs/ 04_lead_source_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print("04_Lead Source Analysis saved")

