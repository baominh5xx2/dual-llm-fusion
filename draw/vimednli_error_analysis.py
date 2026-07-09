import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

df = pd.read_csv('dev.csv')
df = df.dropna(subset=['label', 'pred_label_name'])
df['correct'] = (df['label'] == df['pred_label_name']).astype(int)

with open('vimednli_error_report.txt', 'w', encoding='utf-8') as f:
    f.write("# 1. OVERALL METRICS\n")
    f.write(f"- Total samples: {len(df)}\n")
    f.write(f"- Accuracy: {df['correct'].mean() * 100:.2f}%\n\n")

    df_errors = df[df['correct'] == 0]
    f.write(f"- Total errors: {len(df_errors)}\n\n")

    f.write("# 2. CONFUSION MATRIX\n")
    labels = ['entailment', 'neutral', 'contradiction']
    cm = confusion_matrix(df['label'], df['pred_label_name'], labels=labels)
    cm_df = pd.DataFrame(cm, index=['True ' + l for l in labels], columns=['Pred ' + l for l in labels])
    f.write("```\n" + cm_df.to_string() + "\n```\n\n")

    f.write("# 3. CLASSIFICATION REPORT\n")
    f.write("```\n" + classification_report(df['label'], df['pred_label_name'], labels=labels) + "\n```\n\n")

    f.write("# 4. MOST COMMON CONFUSIONS\n")
    error_counts = df_errors.groupby(['label', 'pred_label_name']).size().reset_index(name='count')
    error_counts = error_counts.sort_values(by='count', ascending=False)
    f.write("```\n" + error_counts.to_string(index=False) + "\n```\n\n")

    f.write("# 5. EXAMPLES OF MOST COMMON ERRORS\n")
    for i, row in error_counts.head(5).iterrows():
        true_l = row['label']
        pred_l = row['pred_label_name']
        f.write(f"### --- TRUE: {true_l.upper()} | PRED: {pred_l.upper()} (Count: {row['count']}) ---\n")
        exs = df_errors[(df_errors['label'] == true_l) & (df_errors['pred_label_name'] == pred_l)].head(5)
        for idx, ex in exs.iterrows():
            f.write(f"**P**: {ex['sentence1']}\n")
            f.write(f"**H**: {ex['sentence2']}\n\n")
