# -*- coding: utf-8 -*-
"""
LLM Inference Prompts — separate from fusion training prompts.
Used only for LLM inference via vLLM or API.
"""
import re

# =============================================================================
# Few-Shot Examples
# =============================================================================

# VINLI Examples
VINLI_FEWSHOT_EXAMPLES = [
    {
        "premise": "Một người bán quán ăn có kết quả xét nghiệm nghi ngờ Covid-19, chưa rõ nguồn lây.",
        "hypothesis": "Chưa rõ nguồn lây của ca nghi nhiễm Covid-19 này.",
        "label": "entailment",
        "reasoning": "Reasoning: H lặp lại chính xác thông tin 'chưa rõ nguồn lây' từ P.\nLABEL=entailment"
    },
    {
        "premise": "Dịch Covid liên quan đến 79 F1 tại công ty.",
        "hypothesis": "Có hơn 70 ca F1 liên quan đến công ty.",
        "label": "entailment",
        "reasoning": "Reasoning: P là 79, H là 'hơn 70'. Vì 79 > 70 nên H đúng logic.\nLABEL=entailment"
    },
    {
        "premise": "Người đàn ông này quê ở Quảng Nam.",
        "hypothesis": "Người đàn ông quê ở huyện Bắc Trà My, tỉnh Quảng Nam.",
        "label": "neutral",
        "reasoning": "Reasoning: H thêm chi tiết 'huyện Bắc Trà My' mà P không đề cập.\nLABEL=neutral"
    },
    {
        "premise": "Thép Nam Kim dự kiến bán 10 triệu cổ phiếu quỹ.",
        "hypothesis": "Thép Nam Kim quyết định bán đi một số cổ phiếu.",
        "label": "entailment",
        "reasoning": "Reasoning: '10 triệu' là một trường hợp của 'một số' (khái quát hóa).\nLABEL=entailment"
    },
    {
        "premise": "Động thái bán ra trong bối cảnh cổ phiếu này đang tăng mạnh.",
        "hypothesis": "Do cổ phiếu đang giảm mạnh nên công ty quyết định bán.",
        "label": "contradiction",
        "reasoning": "Reasoning: P nói 'tăng mạnh', H nói 'giảm mạnh'. Mâu thuẫn trực tiếp.\nLABEL=contradiction"
    },
    {
        "premise": "Tổ chức OECD công bố FDI năm 2020 giảm 38%.",
        "hypothesis": "Nguyên nhân cho sự giảm FDI là do dịch Covid-19.",
        "label": "neutral",
        "reasoning": "Reasoning: H thêm nguyên nhân 'do Covid-19' mà P không nói đến.\nLABEL=neutral"
    }
]

# ViMedNLI Examples
VIMEDNLI_FEWSHOT_EXAMPLES = [
    {
        "premise": "các thử nghiệm đáng chú ý với cr giá tiền baseline giá tiền trên mỗi hồ sơ cũ vầ lactate giá tiền",
        "hypothesis": "bệnh nhân có nồng độ cr giá tiền mol l tăng cr",
        "label": "entailment",
        "reasoning": "Premise ghi nhận 'cr' (creatinine) là 'đáng chú ý' (thường ám chỉ bất thường/tăng). Hypothesis khẳng định nồng độ cr tăng -> entailment. (Lưu ý: văn bản chứa artifact 'giá tiền' do lỗi OCR/xử lý, cần bỏ qua)."
    },
    {
        "premise": "ung thư đại trực tràng di căn đã được thực hiện cắt bỏ đại tràng xích ma",
        "hypothesis": "bệnh nhân không có tiền sử phẫu thuật",
        "label": "contradiction",
        "reasoning": "Premise nêu rõ bệnh nhân đã 'thực hiện cắt bỏ đại tràng'. Hypothesis nói 'không có tiền sử phẫu thuật' -> Mâu thuẫn trực tiếp."
    },
    {
        "premise": "các thử nghiệm đáng chú ý với cr giá tiền baseline giá tiền trên mỗi hồ sơ cũ vầ lactate giá tiền",
        "hypothesis": "bệnh nhân có lượng nitơ urê máu bun cao",
        "label": "neutral",
        "reasoning": "Premise chỉ đề cập đến 'cr' và 'lactate'. Không có thông tin nào về 'bun' (Blood Urea Nitrogen) -> Thiếu thông tin để kết luận -> neutral."
    },
]

# ViANLI Examples
VIANLI_FEWSHOT_EXAMPLES = [
    {
        "premise": "Tọa đàm do Tổng cục Du lịch phối hợp với báo điện tử VnExpress tổ chức ngày 3/4 tại FLC Sầm Sơn, Thanh Hóa.",
        "hypothesis": "Đầu tháng 4 có một buổi gặp mặt trao đổi, nói chuyện thân mật của Tổng cục Du lịch.",
        "label": "entailment",
        "reasoning": "Ngày 3/4 là 'đầu tháng 4'. 'Tọa đàm' tương đương 'buổi gặp mặt trao đổi'. Các thông tin khớp nhau -> entailment."
    },
    {
        "premise": "Ngày 27/4, Huy cùng ba nghi can khác bị Công an Bình Dương tạm giữ để điều tra hành vi Giết người.",
        "hypothesis": "Công an Bình Dương tạm giữ Huy và ba nghi can khác vì hành vi Giết người sáng ngày 27/4.",
        "label": "neutral",
        "reasoning": "Hypothesis thêm chi tiết 'sáng' (morning) mà Premise không đề cập. Việc bắt giữ có thể diễn ra vào chiều hoặc tối -> neutral."
    },
    {
        "premise": "Ngày 13/5 là hạn cuối cùng để chủ nhân may mắn của giải xổ số trị giá 26 triệu USD tới nhận thưởng, song không ai xuất hiện.",
        "hypothesis": "Chủ nhân của giải xổ số trị giá 26 triệu USD phải tới nhận thưởng trước ngày 13/5.",
        "label": "contradiction",
        "reasoning": "Premise nói hạn cuối LÀ 'ngày 13/5' (tức là 13/5 vẫn được). Hypothesis nói 'trước ngày 13/5' (tức là phải xong vào 12/5). Sai lệch về biên thời gian -> contradiction."
    },
]


def get_fewshot_examples(task: str, num_shots: int = 3):
    """Get few-shot examples for a specific task."""
    task = task.lower().strip()
    if task == 'vinli':
        examples = VINLI_FEWSHOT_EXAMPLES
    elif task == 'vimednli':
        examples = VIMEDNLI_FEWSHOT_EXAMPLES
    elif task == 'vianli':
        examples = VIANLI_FEWSHOT_EXAMPLES
    else:
        examples = VINLI_FEWSHOT_EXAMPLES
    return examples[:num_shots]


# =============================================================================
# Shared Instruction
# =============================================================================

BASE_INSTRUCTION = """Phân loại quan hệ NLI giữa Premise và Hypothesis.
Các nhãn:
- entailment: Premise suy ra Hypothesis đúng.
- contradiction: Premise mâu thuẫn với Hypothesis.
- neutral: Hypothesis có thể đúng nhưng không được suy ra từ Premise (chứa thông tin mới).

Chọn 1 trong 3: entailment, neutral, contradiction."""

# =============================================================================
# Zero-Shot Template
# =============================================================================

ZERO_SHOT_TEMPLATE = f"""{BASE_INSTRUCTION}

Premise: {{premise}}
Hypothesis: {{hypothesis}}
LABEL="""


# =============================================================================
# Few-Shot Builder
# =============================================================================

def build_fewshot_prompt(premise: str, hypothesis: str, task: str = 'vinli', num_shots: int = 3) -> str:
    """Build few-shot prompt with examples from training data."""
    examples = get_fewshot_examples(task, num_shots)

    examples_text = ""
    for i, ex in enumerate(examples, 1):
        examples_text += f"Ví dụ {i}:\n"
        examples_text += f"Premise: {ex['premise']}\n"
        examples_text += f"Hypothesis: {ex['hypothesis']}\n"
        examples_text += f"LABEL={ex['label']}\n\n"

    return f"""{BASE_INSTRUCTION}

{examples_text}
BÂY GIỜ:

Premise: {premise}
Hypothesis: {hypothesis}
LABEL="""


# =============================================================================
# Model-Specific Wrappers
# =============================================================================

def wrap_for_qwen(prompt: str) -> str:
    """Wrap prompt for Qwen format (<|im_start|>...<|im_end|>)."""
    return (
        "<|im_start|>system\n"
        "You are a helpful assistant.\n"
        "<|im_end|>\n"
        "<|im_start|>user\n"
        f"{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def wrap_for_llama(prompt: str) -> str:
    """Wrap prompt for Llama 3.x format."""
    return (
        "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n"
        f"{prompt}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n"
    )


def wrap_for_gemma(prompt: str) -> str:
    """Wrap prompt for Gemma format."""
    return (
        "<start_of_turn>user\n"
        f"{prompt}\n"
        "<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


# =============================================================================
# Main Builder
# =============================================================================

def build_llm_prompt(
    premise: str,
    hypothesis: str,
    strategy: str = 'zero_shot',
    model_type: str = 'qwen',
    task: str = 'vinli',
    num_shots: int = 3
) -> str:
    """
    Build prompt for LLM inference.

    Args:
        premise: Premise text
        hypothesis: Hypothesis text
        strategy: 'zero_shot' or 'few_shot'
        model_type: 'qwen', 'llama', or 'gemma'
        task: 'vinli', 'vimednli', or 'vianli'
        num_shots: Number of few-shot examples

    Returns:
        Formatted prompt string for the specified model
    """
    if strategy == 'zero_shot':
        base_prompt = ZERO_SHOT_TEMPLATE.format(
            premise=premise, hypothesis=hypothesis
        )
    elif strategy == 'few_shot':
        base_prompt = build_fewshot_prompt(premise, hypothesis, task, num_shots)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Valid: 'zero_shot', 'few_shot'")

    wrapper = {
        'qwen': wrap_for_qwen,
        'llama': wrap_for_llama,
        'gemma': wrap_for_gemma,
    }.get(model_type.lower())

    return wrapper(base_prompt) if wrapper else base_prompt


# =============================================================================
# Label Parser
# =============================================================================

def parse_llm_label(output: str) -> str:
    """
    Parse label from LLM output.
    Supports: entailment, contradiction, neutral
    """
    output_lower = output.lower().strip()
    valid_labels = ['entailment', 'contradiction', 'neutral']

    # 1. LABEL=xxx pattern
    match = re.search(r'label\s*[:=]\s*(entailment|contradiction|neutral)', output_lower)
    if match:
        return match.group(1)

    # 2. Label in last 100 chars
    last_part = output_lower[-100:] if len(output_lower) > 100 else output_lower
    for label in valid_labels:
        if re.search(fr'\b{label}\b', last_part):
            return label

    # 3. Fallback: any occurrence
    for label in valid_labels:
        if label in output_lower:
            return label

    return output.strip()[:50]


if __name__ == "__main__":
    test_premise = "Tập đoàn Trung Nam vừa bán 35,1% cổ phần cho Hitachi."
    test_hypothesis = "Hitachi có cổ phần trong công ty."

    print("=" * 60)
    print("ZERO-SHOT PROMPT:")
    print("=" * 60)
    print(build_llm_prompt(test_premise, test_hypothesis, 'zero_shot', 'qwen'))

    print("\n" + "=" * 60)
    print("FEW-SHOT PROMPT:")
    print("=" * 60)
    print(build_llm_prompt(test_premise, test_hypothesis, 'few_shot', 'qwen'))
