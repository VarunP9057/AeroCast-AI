import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib'
out_dir = "/Users/varunpawar/Desktop/ML PROJECT/AEROCAST_AI/reports/pdf_figures"
os.makedirs(out_dir, exist_ok=True)

# ----------------- FIGURE 1: Dataset Partitioning -----------------
fig, ax = plt.subplots(figsize=(6, 4.5), dpi=300)
sizes = [80, 20]
labels = ['Training\n80%\n(251)', 'Test\n20%\n(63)']
colors = ['#1f77b4', '#ff7f0e']
explode = (0, 0.05)

wedges, texts = ax.pie(
    sizes, 
    labels=labels, 
    colors=colors, 
    explode=explode,
    startangle=75,
    textprops={'fontsize': 10, 'color': '#111111'}
)
ax.set_title('Dataset partitioning (314 monthly records)', fontsize=12, pad=15)
plt.tight_layout()
plt.savefig(f"{out_dir}/figure1_dataset_partitioning.png", dpi=300, bbox_inches='tight')
plt.close()

# ----------------- FIGURE 2: System Model Flow -----------------
fig, ax = plt.subplots(figsize=(8, 4), dpi=300)
ax.axis('off')

# Box styles
box_kw = dict(boxstyle='square,pad=0.8', facecolor='white', edgecolor='black', linewidth=1.2)
out_box_kw = dict(boxstyle='square,pad=0.6', facecolor='white', edgecolor='black', linewidth=1.0)

ax.text(0.12, 0.5, 'SFO Air Traffic\nHistorical Data\n(1999-2026)', ha='center', va='center', bbox=box_kw, fontsize=9.5)
ax.text(0.40, 0.5, 'Preprocessing\n+ Feature Engineering\n(Lags, Rolling, Cyclical)', ha='center', va='center', bbox=box_kw, fontsize=9.5)
ax.text(0.68, 0.5, 'Task-Specific\nANN & ML Models', ha='center', va='center', bbox=box_kw, fontsize=9.5)

# Output boxes
ax.text(0.92, 0.85, 'Passenger\nForecasting', ha='center', va='center', bbox=out_box_kw, fontsize=8.5)
ax.text(0.92, 0.65, 'Aircraft Landings\nForecasting', ha='center', va='center', bbox=out_box_kw, fontsize=8.5)
ax.text(0.92, 0.45, 'Cargo Demand\nForecasting', ha='center', va='center', bbox=out_box_kw, fontsize=8.5)
ax.text(0.92, 0.25, 'Terminal-Level\nDistribution', ha='center', va='center', bbox=out_box_kw, fontsize=8.5)
ax.text(0.92, 0.05, '+ Operational Pressure Score', ha='center', va='center', fontsize=8.5, style='italic')

# Arrows
arrow_kw = dict(arrowstyle='->', lw=1.2, color='black')
ax.annotate('', xy=(0.28, 0.5), xytext=(0.21, 0.5), arrowprops=arrow_kw)
ax.annotate('', xy=(0.57, 0.5), xytext=(0.51, 0.5), arrowprops=arrow_kw)

# Fan out arrows
ax.annotate('', xy=(0.83, 0.85), xytext=(0.77, 0.55), arrowprops=arrow_kw)
ax.annotate('', xy=(0.83, 0.65), xytext=(0.77, 0.52), arrowprops=arrow_kw)
ax.annotate('', xy=(0.83, 0.45), xytext=(0.77, 0.48), arrowprops=arrow_kw)
ax.annotate('', xy=(0.83, 0.25), xytext=(0.77, 0.45), arrowprops=arrow_kw)

plt.tight_layout()
plt.savefig(f"{out_dir}/figure2_model_flow.png", dpi=300, bbox_inches='tight')
plt.close()

# ----------------- FIGURE 3: Passenger Model Comparison -----------------
fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
models = ['Original ANN', 'Linear Reg.', 'Exp. ANN', 'Random Forest']
r2_scores = [87.67, 84.17, 81.70, 18.93]
colors = ['#1f77b4', '#aec7e8', '#ff7f0e', '#2ca02c']

bars = ax.bar(models, r2_scores, color=colors, width=0.55, edgecolor='black', linewidth=0.8)
ax.set_ylabel('Test R² Score (%)', fontsize=10)
ax.set_ylim(0, 100)
ax.set_title('Passenger Forecasting: Model Accuracy (R²) Comparison', fontsize=11, pad=10)
ax.grid(axis='y', linestyle='--', alpha=0.5)

for bar in bars:
    height = bar.get_height()
    ax.annotate(f'{height:.2f}%',
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),  
                textcoords="offset points",
                ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(f"{out_dir}/figure3_passenger_model_comparison.png", dpi=300, bbox_inches='tight')
plt.close()

# ----------------- FIGURE 4: Operational Pressure Regression Comparison -----------------
fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
x = np.arange(3)
width = 0.2

# Metrics: MAE, RMSE, R2*100
ann_vals = [4.14, 5.51, 76.46]
lr_vals = [6.20, 7.41, 57.44]
et_vals = [7.36, 8.65, 42.11]
rf_vals = [14.85, 15.79, 0] # negative R2 clamped to 0 for chart

b1 = ax.bar(x - 1.5*width, ann_vals, width, label='ANN', color='#1f77b4', edgecolor='black', linewidth=0.8)
b2 = ax.bar(x - 0.5*width, lr_vals, width, label='Linear Reg', color='#ff7f0e', edgecolor='black', linewidth=0.8)
b3 = ax.bar(x + 0.5*width, et_vals, width, label='Extra Trees', color='#2ca02c', edgecolor='black', linewidth=0.8)
b4 = ax.bar(x + 1.5*width, rf_vals, width, label='Random Forest', color='#d62728', edgecolor='black', linewidth=0.8)

ax.set_xticks(x)
ax.set_xticklabels(['MAE (Lower is Better)', 'RMSE (Lower is Better)', 'R² × 100 (Higher is Better)'], fontsize=9.5)
ax.set_ylabel('Score / Value', fontsize=10)
ax.set_title('Operational Pressure Index: Model Performance Comparison', fontsize=11, pad=10)
ax.legend(fontsize=8.5, loc='upper right')
ax.grid(axis='y', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(f"{out_dir}/figure4_regression_metrics.png", dpi=300, bbox_inches='tight')
plt.close()

print("All 4 figures generated successfully!")
