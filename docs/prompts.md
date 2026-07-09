# Prompt Templates

**Files**: `src/prompts.py`, `src/prompt_examples.py`, `src/llm_prompt.py`

## Model-Specific Formats

Three chat template formats are supported:

### Qwen (also SeaLLMs, Sailor)
```
<|im_start|>system
{system_instruction}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
```

### Llama 3.x
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
{system_instruction}<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{user_message}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
```

### Gemma
```
<start_of_turn>user
### Hệ thống:
{system_instruction}

### Câu hỏi: {task_desc}
Premise: {prem}
Hypothesis: {hyp}
### Trả lời chỉ một nhãn trong {label_set}.
<end_of_turn>
<start_of_turn>model
```

## System Instruction

```
Bạn là một mô hình ngôn ngữ phân loại NLI tiếng Việt.
```
(Vietnamese: "You are a language model that classifies Vietnamese NLI.")

## Task-Specific Prompts

Each prompt class has per-task methods that customize the task description and label set:

| Task | Description | Labels |
|------|-------------|--------|
| `vianli` | "Phân tích cặp câu adversarial tiếng Việt." | {entailment, neutral, contradiction} |
| `vinli` | "Phân tích cặp câu tiếng Việt thông thường." | {entailment, neutral, contradiction} |
| `vimednli` | "Phân tích cặp câu y tế tiếng Việt." | {entailment, neutral, contradiction} |
| `vlsp2021` | "Phân tích cặp câu Việt-Anh/Việt trong task vnNLI (VLSP 2021)..." | {agree, disagree, neutral} |

## Advanced Prompt Strategies

Beyond basic zero-shot, `src/prompts.py` provides three additional builders:

### FewShotPromptBuilder
Injects training examples before the query:
```
### Nhiệm vụ: {task_desc}

Dưới đây là một số ví dụ:
Ví dụ 1: Premise: ... Hypothesis: ... Label: ...
...

Bây giờ hãy phân tích cặp câu sau:
Premise: {prem}
Hypothesis: {hyp}
```

### CoTPromptBuilder
Chain-of-Thought with step-by-step reasoning template:
```
Hãy phân tích từng bước:
1. Premise nói về điều gì?
2. Hypothesis nói về điều gì?
3. So sánh nội dung:
   - Nếu Hypothesis được suy ra từ Premise → entailment
   - Nếu Hypothesis mâu thuẫn với Premise → contradiction
   - Nếu không đủ thông tin → neutral
...
```

### FewShotCoTPromptBuilder
Combines few-shot examples with brief reasoning per example.

## LLM Inference Prompts

**File**: `src/llm_prompt.py`

Separate prompt system for zero-shot / few-shot LLM inference via vLLM or API. Uses a simpler `LABEL=xxx` output format:

```
Phân loại quan hệ NLI giữa Premise và Hypothesis.
Các nhãn: entailment, contradiction, neutral

Premise: {premise}
Hypothesis: {hypothesis}
LABEL=
```

Includes per-dataset few-shot examples with reasoning chains (ViNLI, ViMedNLI, ViANLI).

## Few-Shot Examples

**File**: `src/prompt_examples.py`

Hardcoded training examples for few-shot prompts:
- **ViNLI**: 3 examples per label (9 total), domain: news/general Vietnamese
- **ViMedNLI**: 3 examples per label (9 total), domain: Vietnamese medical records

Examples are tuples of `(premise, hypothesis, label_string)`.
