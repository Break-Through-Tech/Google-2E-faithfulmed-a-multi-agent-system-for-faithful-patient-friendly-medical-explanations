import matplotlib.pyplot as plt
import numpy as np

# Data from your presentation slide
datasets = ['MTSamples\n(Clinical Notes)', 'MedlinePlus\n(Knowledge Base)', 'MedAESQA\n(Evaluation)']
raw = [4999, 2033, 7325]
cleaned = [2338, 1113, 100]
used = [50, 2403, 400]

x = np.arange(len(datasets))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 6))

# Create grouped bars
rects1 = ax.bar(x - width, raw, width, label='Raw', color='#A0C4FF')
rects2 = ax.bar(x, cleaned, width, label='Cleaned', color='#4361EE')
rects3 = ax.bar(x + width, used, width, label='Used in Pipeline', color='#000000')

# Add labels, title, and custom x-axis tick labels
ax.set_ylabel('Count / Passages', fontsize=12, fontweight='bold')
ax.set_title('Data Cleaning & Preparation Flow', fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(datasets, fontsize=11, fontweight='bold')
ax.legend(fontsize=11, loc='upper right')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Function to attach a text label above each bar
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:,}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10)

autolabel(rects1)
autolabel(rects2)
autolabel(rects3)

plt.tight_layout()
plt.savefig('data_cleaning_chart.png', dpi=300)
print("Chart saved as data_cleaning_chart.png")
plt.show()