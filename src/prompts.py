"""
Prompt classes for different model types (Gemma, Llama, Qwen)
"""
from src.config import SYSTEM_INSTR


class GemmaPrompt:
    """
    Prompt class for Gemma (Gemma / Gemma 2 / Gemma 3 IT)
    Format:
    <start_of_turn>user ... <end_of_turn>
    <start_of_turn>model
    """
    
    def __init__(self):
        self.system_instruction = SYSTEM_INSTR
    
    def _base_user_block(self, task_desc: str, prem: str, hyp: str, label_set: str) -> str:
        return (
            "<start_of_turn>user\n"
            f"### Hệ thống:\n{self.system_instruction}\n\n"
            f"### Câu hỏi: {task_desc}\n"
            f"Premise / Sentence 1: {prem}\n"
            f"Hypothesis / Sentence 2: {hyp}\n"
            f"### Trả lời chỉ một nhãn trong {label_set}.\n"
            "<end_of_turn>\n"
            "<start_of_turn>model\n"
        )
    
    def vianli_prompt(self, prem, hyp):
        return self._base_user_block(
            "Phân tích cặp câu adversarial tiếng Việt.",
            prem, hyp,
            "{entailment, neutral, contradiction}",
        )
    
    def vimednli_prompt(self, prem, hyp):
        return self._base_user_block(
            "Phân tích cặp câu y tế tiếng Việt.",
            prem, hyp,
            "{entailment, neutral, contradiction}",
        )
    
    def vinli_prompt(self, prem, hyp):
        return self._base_user_block(
            "Phân tích cặp câu tiếng Việt thông thường.",
            prem, hyp,
            "{entailment, neutral, contradiction}",
        )
    
    def vlsp2021_prompt(self, prem, hyp):
        return self._base_user_block(
            "Phân tích cặp câu Việt-Anh/Việt trong task vnNLI (VLSP 2021). "
            "Nhiệm vụ: xác định quan hệ ngữ nghĩa giữa hai câu là 'agree', 'disagree' hoặc 'neutral'.",
            prem, hyp,
            "{agree, disagree, neutral}",
        )


class LlamaPrompt:
    """
    Prompt class for Llama 3.x Instruct.
    Format:
    <|begin_of_text|><|start_header_id|>system<|end_header_id|> ... <|eot_id|>
    <|start_header_id|>user<|end_header_id|> ... <|eot_id|>
    <|start_header_id|>assistant<|end_header_id|>
    """
    
    def __init__(self):
        self.system_instruction = SYSTEM_INSTR
    
    def _wrap(self, user_msg: str) -> str:
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n"
            f"{self.system_instruction}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n"
            f"{user_msg}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n"
        )
    
    def vianli_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu adversarial tiếng Việt.\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {entailment, neutral, contradiction}."
        )
        return self._wrap(user_msg)
    
    def vimednli_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu y tế tiếng Việt.\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {entailment, neutral, contradiction}."
        )
        return self._wrap(user_msg)
    
    def vinli_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu tiếng Việt thông thường.\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {entailment, neutral, contradiction}."
        )
        return self._wrap(user_msg)
    
    def vlsp2021_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu Việt-Anh/Việt trong task vnNLI (VLSP 2021).\n"
            "Nhiệm vụ: xác định quan hệ ngữ nghĩa giữa hai câu là 'agree', 'disagree' hoặc 'neutral'.\n"
            f"Sentence 1: {prem}\n"
            f"Sentence 2: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {agree, disagree, neutral}."
        )
        return self._wrap(user_msg)


class QwenPrompt:
    """
    Prompt class for Qwen 2 / Qwen 3 Instruct (non-thinking), SeaLLMs, and Sailor.
    Format:
    <|im_start|>role ... <|im_end|>
    
    Note: SeaLLMs and Sailor models also use this format.
    """
    
    def __init__(self):
        self.system_instruction = SYSTEM_INSTR
    
    def _wrap(self, user_msg: str) -> str:
        return (
            "<|im_start|>system\n"
            f"{self.system_instruction}<|im_end|>\n"
            "<|im_start|>user\n"
            f"{user_msg}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
    
    def vianli_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu adversarial tiếng Việt.\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {entailment, neutral, contradiction}."
        )
        return self._wrap(user_msg)
    
    def vimednli_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu y tế tiếng Việt.\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {entailment, neutral, contradiction}."
        )
        return self._wrap(user_msg)
    
    def vinli_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu tiếng Việt thông thường.\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {entailment, neutral, contradiction}."
        )
        return self._wrap(user_msg)
    
    def vlsp2021_prompt(self, prem, hyp):
        user_msg = (
            "### Câu hỏi: Phân tích cặp câu Việt-Anh/Việt trong task vnNLI (VLSP 2021).\n"
            "Nhiệm vụ: xác định quan hệ ngữ nghĩa giữa hai câu là 'agree', 'disagree' hoặc 'neutral'.\n"
            f"Sentence 1: {prem}\n"
            f"Sentence 2: {hyp}\n"
            "### Trả lời chỉ một nhãn trong {agree, disagree, neutral}."
        )
        return self._wrap(user_msg)


# Initialize prompt instances
gemma_prompt = GemmaPrompt()
llama_prompt = LlamaPrompt()
qwen_prompt = QwenPrompt()


# ============================================================================
# Advanced Prompt Strategies: Few-Shot and Chain-of-Thought
# ============================================================================

class FewShotPromptBuilder:
    """
    Builds few-shot prompts with examples from training data.
    Supports all model types (Gemma, Llama, Qwen).
    """
    
    # Mapping from task to label set description
    LABEL_SETS = {
        'vianli': '{entailment, neutral, contradiction}',
        'vinli': '{entailment, neutral, contradiction}',
        'vimednli': '{entailment, neutral, contradiction}',
        'vlsp2021': '{agree, disagree, neutral}',
    }
    
    TASK_DESCRIPTIONS = {
        'vianli': 'Phân tích cặp câu adversarial tiếng Việt.',
        'vinli': 'Phân tích cặp câu tiếng Việt thông thường.',
        'vimednli': 'Phân tích cặp câu y tế tiếng Việt.',
        'vlsp2021': 'Phân tích cặp câu Việt-Anh/Việt trong task vnNLI.',
    }
    
    def __init__(self, model_type: str = 'qwen', num_shots: int = 3):
        self.model_type = model_type
        self.num_shots = num_shots
        self.base_prompt = {
            'gemma': gemma_prompt,
            'llama': llama_prompt, 
            'qwen': qwen_prompt
        }[model_type]
    
    def _format_examples(self, examples: dict) -> str:
        """Format examples into a string."""
        lines = ["Dưới đây là một số ví dụ:\n"]
        idx = 1
        for label, example_list in examples.items():
            for prem, hyp, lbl in example_list:
                lines.append(f"Ví dụ {idx}:")
                lines.append(f"Premise: {prem}")
                lines.append(f"Hypothesis: {hyp}")
                lines.append(f"Label: {lbl}\n")
                idx += 1
        return "\n".join(lines)
    
    def build_prompt(self, prem: str, hyp: str, task: str, examples: dict = None) -> str:
        """
        Build few-shot prompt with examples.
        
        Args:
            prem: Premise text
            hyp: Hypothesis text  
            task: Task name
            examples: Dict of label -> list of (prem, hyp, label) tuples
        """
        from src.prompt_examples import get_fewshot_examples
        
        if examples is None:
            examples = get_fewshot_examples(task, self.num_shots)
        
        examples_str = self._format_examples(examples)
        task_desc = self.TASK_DESCRIPTIONS.get(task, 'Phân tích cặp câu.')
        label_set = self.LABEL_SETS.get(task, '{entailment, neutral, contradiction}')
        
        user_msg = (
            f"### Nhiệm vụ: {task_desc}\n\n"
            f"{examples_str}\n"
            f"Bây giờ hãy phân tích cặp câu sau:\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n"
            f"### Trả lời chỉ một nhãn trong {label_set}."
        )
        
        return self.base_prompt._wrap(user_msg)


class CoTPromptBuilder:
    """
    Builds Chain-of-Thought prompts for step-by-step reasoning.
    """
    
    COT_TEMPLATE = """Hãy phân tích từng bước:
1. Premise nói về điều gì?
2. Hypothesis nói về điều gì?
3. So sánh nội dung:
   - Nếu Hypothesis được suy ra từ Premise → entailment
   - Nếu Hypothesis mâu thuẫn với Premise → contradiction
   - Nếu không đủ thông tin để kết luận → neutral

Premise: {premise}
Hypothesis: {hypothesis}

Hãy phân tích và trả lời với định dạng:
Phân tích: [lý do của bạn]
Kết luận: [label]"""

    COT_TEMPLATE_VLSP = """Hãy phân tích từng bước:
1. Sentence 1 nói về điều gì?
2. Sentence 2 nói về điều gì?
3. So sánh nội dung:
   - Nếu hai câu đồng ý với nhau → agree
   - Nếu hai câu mâu thuẫn → disagree
   - Nếu không liên quan hoặc không đủ thông tin → neutral

Sentence 1: {premise}
Sentence 2: {hypothesis}

Hãy phân tích và trả lời với định dạng:
Phân tích: [lý do của bạn]
Kết luận: [label]"""
    
    def __init__(self, model_type: str = 'qwen'):
        self.model_type = model_type
        self.base_prompt = {
            'gemma': gemma_prompt,
            'llama': llama_prompt,
            'qwen': qwen_prompt
        }[model_type]
    
    def build_prompt(self, prem: str, hyp: str, task: str) -> str:
        """Build CoT prompt."""
        if task == 'vlsp2021':
            template = self.COT_TEMPLATE_VLSP
        else:
            template = self.COT_TEMPLATE
        
        user_msg = template.format(premise=prem, hypothesis=hyp)
        return self.base_prompt._wrap(user_msg)


class FewShotCoTPromptBuilder:
    """Combines Few-Shot examples with Chain-of-Thought reasoning."""
    
    def __init__(self, model_type: str = 'qwen', num_shots: int = 3):
        self.model_type = model_type
        self.num_shots = num_shots
        self.base_prompt = {
            'gemma': gemma_prompt,
            'llama': llama_prompt,
            'qwen': qwen_prompt
        }[model_type]
    
    def _format_examples_with_reasoning(self, examples: dict, task: str) -> str:
        """Format examples with brief reasoning."""
        lines = ["Dưới đây là một số ví dụ với giải thích:\n"]
        idx = 1
        
        reasoning_templates = {
            'entailment': 'Hypothesis được suy ra trực tiếp từ Premise.',
            'contradiction': 'Hypothesis mâu thuẫn với thông tin trong Premise.',
            'neutral': 'Không đủ thông tin để xác định Hypothesis từ Premise.',
            'agree': 'Hai câu đồng ý với nhau.',
            'disagree': 'Hai câu mâu thuẫn với nhau.',
        }
        
        for label, example_list in examples.items():
            for prem, hyp, lbl in example_list:
                reasoning = reasoning_templates.get(lbl, 'Phân tích ngữ nghĩa.')
                lines.append(f"Ví dụ {idx}:")
                lines.append(f"Premise: {prem}")
                lines.append(f"Hypothesis: {hyp}")
                lines.append(f"Phân tích: {reasoning}")
                lines.append(f"Kết luận: {lbl}\n")
                idx += 1
        return "\n".join(lines)
    
    def build_prompt(self, prem: str, hyp: str, task: str, examples: dict = None) -> str:
        """Build Few-Shot + CoT prompt."""
        from src.prompt_examples import get_fewshot_examples
        
        if examples is None:
            examples = get_fewshot_examples(task, self.num_shots)
        
        examples_str = self._format_examples_with_reasoning(examples, task)
        
        if task == 'vlsp2021':
            label_set = '{agree, disagree, neutral}'
        else:
            label_set = '{entailment, neutral, contradiction}'
        
        user_msg = (
            f"{examples_str}\n"
            f"Bây giờ hãy phân tích cặp câu sau theo cách tương tự:\n"
            f"Premise: {prem}\n"
            f"Hypothesis: {hyp}\n\n"
            f"Hãy phân tích và trả lời với định dạng:\n"
            f"Phân tích: [lý do của bạn]\n"
            f"Kết luận: [một nhãn trong {label_set}]"
        )
        
        return self.base_prompt._wrap(user_msg)
