import matplotlib.pyplot as plt
import numpy as np

# Data
models = ['Logistic\nRegression', 'XGBoost']
accuracy = [65.0, 73.81]
colors = ['#dc2626', '#16a34a']

# Create figure
plt.figure(figsize=(10, 6))
bars = plt.bar(models, accuracy, color=colors, alpha=0.7, edgecolor='black', linewidth=2)

# Labels and title
plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
plt.title('Model Performance Comparison', fontsize=16, fontweight='bold', pad=20)
plt.ylim(0, 100)
plt.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels on bars
for bar, acc in zip(bars, accuracy):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{acc}%', ha='center', va='bottom', fontsize=14, fontweight='bold')

# Add improvement annotation
improvement = accuracy[1] - accuracy[0]
plt.text(0.5, 80, f'Improvement: +{improvement:.2f}%',
         ha='center', fontsize=12,
         bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
print('✓ Chart saved as model_comparison.png')
