import pandas as pd

# VINLI
print("="*80)
print("VINLI SAMPLES")
print("="*80)
df = pd.read_csv('data/vinli/train.csv')
for label, label_name in [(0, 'entailment'), (1, 'contradiction'), (2, 'neutral')]:
    sample = df[df['label'] == label].iloc[3]
    print(f"\n{label_name.upper()}:")
    print(f"P: {sample['sentence1']}")
    print(f"H: {sample['sentence2']}")

# VIMEDNLI
print("\n" + "="*80)
print("VIMEDNLI SAMPLES")
print("="*80)
df = pd.read_csv('data/vimednli/train.csv')
for label, label_name in [(0, 'entailment'), (1, 'neutral'), (2, 'contradiction')]:
    sample = df[df['label'] == label].iloc[3]
    print(f"\n{label_name.upper()}:")
    print(f"P: {sample['sentence1']}")
    print(f"H: {sample['sentence2']}")

# VIANLI
print("\n" + "="*80)
print("VIANLI SAMPLES")
print("="*80)
df = pd.read_csv('data/vianli/train.csv')
for label, label_name in [(0, 'entailment'), (1, 'neutral'), (2, 'contradiction')]:
    sample = df[df['label'] == label].iloc[3]
    print(f"\n{label_name.upper()}:")
    print(f"P: {sample['sentence1']}")
    print(f"H: {sample['sentence2']}")
