# Datasets

**Files**: `src/data_loader.py`, `src/dataset.py`

## Supported Datasets

| Dataset | Source | Labels | Domain | Split |
|---------|--------|--------|--------|-------|
| **ViANLI** | HuggingFace (`uitnlp/ViANLI`) | entailment, neutral, contradiction | Adversarial Vietnamese | train / validation / test |
| **ViNLI** | Local CSV (`data/vinli/`) | entailment, contradiction, neutral | General Vietnamese | train / dev / test |
| **ViMedNLI** | Local CSV (`data/vimednli/`) | entailment, neutral, contradiction | Vietnamese Medical | train / dev / test |
| **VLSP 2021** | Local CSV (`data/vlsp2021/`) | agree, disagree, neutral | Vietnamese-English mixed | train / dev / test |

## Label Maps

```python
LABEL_MAPS = {
    "vinli":     {"entailment": 0, "contradiction": 1, "neutral": 2},
    "vimednli":  {"entailment": 0, "neutral": 1, "contradiction": 2},
    "vianli":    {"entailment": 0, "neutral": 1, "contradiction": 2},
    "vlsp2021":  {"contradiction": 0, "neutral": 1, "entailment": 2},
}
```

> Note: label ordering differs across datasets. The system handles this automatically via `get_label_map()`.

## Dataset Classes

Three dataset classes in `src/dataset.py`, one per model mode:

### DualEncoderDecoderDataset (Hybrid)
- Tokenizes premise+hypothesis with **encoder tokenizer** (sentence pair).
- Formats a chat prompt using the **decoder's prompt template** (model + task specific).
- Tokenizes the prompt with **decoder tokenizer**.
- Returns: `input_ids_encoder`, `attention_mask_encoder`, `input_ids_decoder`, `attention_mask_decoder`, `label`.

### EncoderOnlyDataset
- Tokenizes `(premise, hypothesis)` as a sentence pair with encoder tokenizer.
- Returns: `input_ids_encoder`, `attention_mask_encoder`, `label`.

### DecoderOnlyDataset
- Formats a chat prompt (model + task specific).
- Tokenizes with decoder tokenizer.
- Returns: `input_ids_decoder`, `attention_mask_decoder`, `label`.

## Prompt Routing

Each dataset class maps `task → prompt_method` and `model_type → prompt_instance`:

```python
TASK_TO_METHOD = {
    'vianli': 'vianli_prompt', 'vinli': 'vinli_prompt',
    'vimednli': 'vimednli_prompt', 'vlsp2021': 'vlsp2021_prompt',
}
MODEL_PROMPTS = {
    'gemma': gemma_prompt, 'llama': llama_prompt, 'qwen': qwen_prompt
}
```

## PhoBERT Word Segmentation

PhoBERT requires pre-tokenization via word segmentation. When `encoder_model` contains `"phobert"`:
- Max length is capped to 256 (PhoBERT's limit is 258).
- `underthesea.word_tokenize(text, format="text")` is applied to premise and hypothesis.
- Falls back to simple whitespace normalization if `underthesea` is not installed.

## Data Loading

| Function | Purpose |
|----------|---------|
| `load_vianli()` | Loads from HuggingFace `uitnlp/ViANLI` |
| `load_csv_dataset(name)` | Loads from `data/{name}/{train,dev,test}.csv` |
| `load_dataset_by_name(name)` | Dispatches to the correct loader |
| `get_label_map(name)` | Returns label → id mapping |

CSV datasets are loaded via pandas and converted to HuggingFace `Dataset` objects for uniform handling.
