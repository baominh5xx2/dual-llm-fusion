"""
LLM Inference with vLLM for Vietnamese NLI Tasks
Supports: ViaNLI, ViNLI, ViMedNLI
Reuses prompts from src/prompts.py and data loaders from src/data_loader.py
"""
import argparse
import re
import sys
import os
from pathlib import Path

# Add project root to path for src imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import torch
import time
from datetime import datetime
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix

from vllm import LLM, SamplingParams

from src.data_loader import load_dataset_by_name, get_label_map
from src.prompts import (
    gemma_prompt, llama_prompt, qwen_prompt,
    FewShotPromptBuilder, CoTPromptBuilder, FewShotCoTPromptBuilder
)
from src.config import LABEL_MAPS


# Model type to prompt mapping
MODEL_PROMPTS = {
    'gemma': gemma_prompt,
    'llama': llama_prompt,
    'qwen': qwen_prompt
}

# Task to prompt method mapping
TASK_TO_METHOD = {
    'vianli': 'vianli_prompt',
    'vinli': 'vinli_prompt',
    'vimednli': 'vimednli_prompt',
    'vlsp2021': 'vlsp2021_prompt',
}


def parse_label(text: str, label_map: dict) -> str:
    """
    Extract predicted label from LLM output text.
    Tries to match LABEL=xxx pattern first, then any valid label.
    """
    text_lower = text.lower().strip()
    
    # Try LABEL=xxx pattern first (text is already lowercase)
    match = re.search(r'label\s*=\s*(entailment|contradiction|neutral|agree|disagree)', text_lower)
    if match:
        return match.group(1)
    
    # Try alternative patterns: **LABEL=xxx** or LABEL:xxx
    match = re.search(r'\*\*label\s*=\s*(entailment|contradiction|neutral|agree|disagree)\*\*', text_lower)
    if match:
        return match.group(1)
        
    match = re.search(r'label\s*:\s*(entailment|contradiction|neutral|agree|disagree)', text_lower)
    if match:
        return match.group(1)
    
    # Try finding the label at the end of text (last line)
    last_line = text_lower.strip().split('\n')[-1]
    for label in ['entailment', 'contradiction', 'neutral', 'agree', 'disagree']:
        if label in last_line:
            return label
    
    # Direct match anywhere in text
    for label in label_map.values():
        if str(label).lower() in text_lower:
            return label
    
    # Fallback: return the entire text if no match (for debugging)
    return text.strip()[:50]


def build_prompts(data, task: str, model_type: str, strategy: str = 'zero_shot', num_shots: int = 3) -> list:
    """
    Build prompts for all samples using selected strategy.
    Uses dedicated LLM prompts from src/llm_prompt.py
    
    Args:
        data: Dataset samples
        task: Task name
        model_type: Model type (gemma/llama/qwen)
        strategy: Prompt strategy (zero_shot/few_shot/cot/few_shot_cot)
        num_shots: Number of examples per class for few-shot
    """
    # Import the new LLM prompt builder
    from src.llm_prompt import build_llm_prompt
    
    prompts = []
    for item in data:
        # Try multiple common keys for premise and hypothesis
        prem = str(item.get('sentence1') or item.get('premise') or item.get('text_a') or '')
        hyp = str(item.get('sentence2') or item.get('hypothesis') or item.get('text_b') or '')
        
        prem = ' '.join(prem.split())
        hyp = ' '.join(hyp.split())
        
        if not prem:
            print(f"WARNING: Empty premise found in task {task}. Keys: {item.keys()}")
        if not hyp:
             print(f"WARNING: Empty hypothesis found in task {task}. Keys: {item.keys()}")
        
        prompt = build_llm_prompt(
            premise=prem,
            hypothesis=hyp,
            strategy=strategy,
            model_type=model_type,
            task=task,
            num_shots=num_shots
        )
        prompts.append(prompt)
    
    return prompts


def run_inference(args, llm=None):
    """Main inference function.
    
    Args:
        args: Command line arguments
        llm: Optional vLLM model instance to reuse (avoids re-initialization)
    
    Returns:
        llm: The vLLM model instance (for reuse in subsequent calls)
    """
    print("="*80)
    print("LLM INFERENCE WITH vLLM")
    print("="*80)
    print(f"Model: {args.model}")
    print(f"Model Type: {args.model_type}")
    print(f"Task: {args.task}")
    print(f"Split: {args.split}")
    print("="*80)
    
    # Load dataset
    print(f"\nLoading dataset: {args.task}")
    train_data, val_data, test_data = load_dataset_by_name(args.task)
    
    if args.split == 'train':
        data = train_data
    elif args.split == 'val':
        data = val_data
    else:
        data = test_data
    
    # Limit samples if specified
    if args.max_samples and args.max_samples > 0:
        data = data.select(range(min(args.max_samples, len(data))))
    
    print(f"Samples to process: {len(data)}")
    
    # Get label map
    label_map = get_label_map(args.task)
    label_names = [label_map[i] for i in range(len(label_map))]
    print(f"Labels: {label_names}")

    # Build prompts
    print(f"\nBuilding prompts... (strategy: {args.prompt_strategy})")
    prompts = build_prompts(data, args.task, args.model_type, args.prompt_strategy, args.num_shots)
    print(f"Generated {len(prompts)} prompts")
    
    # Check if using OpenAI API or vLLM
    if args.use_api:
        from openai import OpenAI
        import concurrent.futures
        
        print(f"\nInitializing OpenAI Client (Base URL: {args.base_url})")
        
        # Custom headers to bypass Cloudflare
        custom_headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        
        client = OpenAI(
            api_key=args.api_key, 
            base_url=args.base_url, 
            default_headers=custom_headers
        )
        
        print("\nRunning inference via API...")
        results = []
        correct = 0
        
        start_time = time.time()
        
        def call_api(idx, prompt):
            try:
                # Chat template for API
                messages = [{"role": "user", "content": prompt}]
                response = client.chat.completions.create(
                    model=args.model,
                    messages=messages,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                    stop=args.stop_tokens.split(',') if args.stop_tokens else None
                )
                return idx, response.choices[0].message.content
            except Exception as e:
                return idx, f"ERROR: {e}"

        # Run in parallel (Limit concurrency to avoid WAF blocking)
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            # Submit all tasks
            future_to_idx = {executor.submit(call_api, i, p): i for i, p in enumerate(prompts)}
            
            # Process as they complete
            for future in tqdm(concurrent.futures.as_completed(future_to_idx), total=len(prompts), desc="API Requests"):
                i, generated_text = future.result()
                
                # Get true label
                true_label_val = data[i]['label']
                if isinstance(true_label_val, int):
                    true_label = label_map[true_label_val] # Use map directly to get string
                else:
                    true_label = str(true_label_val)
                
                # Parse predicted label
                pred_label = parse_label(generated_text, label_map)
                
                # Check correctness
                is_correct = pred_label.lower() == true_label.lower()
                if is_correct:
                    correct += 1
                
                results.append({
                    'sample_id': i,
                    'true_label': true_label,
                    'pred_label': pred_label,
                    'pred_text': generated_text,  # Keep full text for API debugging
                    'correct': 1 if is_correct else 0
                })
                
        # Sort results by ID to maintain order
        results.sort(key=lambda x: x['sample_id'])
        end_time = time.time()
        
        
    else:
        # vLLM Logic - Reuse existing llm if provided
        if llm is None:
            print(f"\nInitializing vLLM with model: {args.model}")
            if args.quantization:
                print(f"Using quantization: {args.quantization}")
            if args.dtype:
                print(f"Using dtype: {args.dtype}")
            
            llm = LLM(
                model=args.model,
                trust_remote_code=True,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                quantization=args.quantization,
                dtype=args.dtype if args.dtype else "auto",
                enforce_eager=args.enforce_eager,
            )
        else:
            print(f"\nReusing existing vLLM model instance")
        
        # Sampling params
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            stop=args.stop_tokens.split(',') if args.stop_tokens else None,
        )
        
        print(f"\nSampling params: temp={args.temperature}, top_p={args.top_p}, max_tokens={args.max_tokens}")
        
        # Run inference
        print("\nRunning inference...")
        start_time = time.time()
        outputs = llm.generate(prompts, sampling_params)
        end_time = time.time()
        
        # Process results
        results = []
        correct = 0
        
        for i, output in enumerate(tqdm(outputs, desc="Processing outputs")):
            generated_text = output.outputs[0].text
            
            # Get true label
            true_label_val = data[i]['label']
            if isinstance(true_label_val, int):
                true_label = label_map[true_label_val] # Use map directly
            else:
                true_label = str(true_label_val)
            
            # Parse predicted label
            pred_label = parse_label(generated_text, label_map)
            
            # Check correctness
            is_correct = pred_label.lower() == true_label.lower()
            if is_correct:
                correct += 1
            
            results.append({
                'sample_id': i,
                'true_label': true_label,
                'pred_label': pred_label,
                'pred_text': generated_text[:200],  # Truncate for CSV
                'correct': 1 if is_correct else 0
            })
    
    # Create DataFrame
    results_df = pd.DataFrame(results)
    
    # Calculate metrics
    accuracy = correct / len(results) * 100
    
    # Calculate Macro F1 early (for logging)
    y_true = results_df['true_label'].str.lower()
    y_pred = results_df['pred_label'].str.lower()
    valid_labels = [l.lower() for l in label_names]
    
    try:
        from sklearn.metrics import f1_score
        macro_f1 = f1_score(y_true, y_pred, labels=valid_labels, average='macro')
    except Exception as e:
        print(f"Warning: Could not calculate F1 score: {e}")
        macro_f1 = 0.0
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_short = args.model.split('/')[-1]
    filename = f"llm_preds_{args.task}_{model_short}_{args.split}_{timestamp}.csv"
    output_path = output_dir / filename
    
    results_df.to_csv(output_path, index=False)
    print(f"\n✓ Results saved to: {output_path}", flush=True)

    # =========================================================================
    # LOGGING TO CENTRAL CSV (SAFELY BEFORE PLOTTING)
    # =========================================================================
    log_file = output_dir / "inference_experiments_log.csv"
    
    # Calculate stats
    inference_time = end_time - start_time
    samples_per_sec = len(results) / inference_time if inference_time > 0 else 0
    max_memory_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0
    
    log_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model,
        "task": args.task,
        "split": args.split,
        "strategy": args.prompt_strategy,
        "shots": args.num_shots,
        "quantization": args.quantization,
        "dtype": args.dtype,
        "max_tokens": args.max_tokens,
        "accuracy": f"{accuracy:.2f}",
        "macro_f1": f"{macro_f1:.4f}",
        "inference_time_sec": f"{inference_time:.2f}",
        "samples_per_sec": f"{samples_per_sec:.2f}",
        "gpu_vram_gb": f"{max_memory_gb:.2f}",
        "total_samples": len(results)
    }
    
    # Append to CSV
    log_df = pd.DataFrame([log_entry])
    if log_file.exists():
        log_df.to_csv(log_file, mode='a', header=False, index=False)
    else:
        log_df.to_csv(log_file, mode='w', header=True, index=False)
        
    print(f"✓ Experiment metrics logged to: {log_file.resolve()}", flush=True)

    # Print summary
    print("\n" + "="*80)
    print("INFERENCE RESULTS")
    print("="*80)
    print(f"Total Samples: {len(results)}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")
    
    print(f"\nPer-class breakdown:")
    for label in label_names:
        class_samples = results_df[results_df['true_label'].str.lower() == label.lower()]
        if len(class_samples) > 0:
            class_acc = class_samples['correct'].mean() * 100
            print(f"  {label}: {class_acc:.2f}% ({class_samples['correct'].sum()}/{len(class_samples)})")
    
    print("\n" + "="*40, flush=True)
    print("CLASSIFICATION REPORT (F1-score is key metric)", flush=True)
    print("="*40, flush=True)
    try:
        report = classification_report(y_true, y_pred, labels=valid_labels, digits=4)
        print(report, flush=True)
        print("-" * 40, flush=True)
        print(f"MACRO F1 SCORE: {macro_f1:.4f}", flush=True)
        print("-" * 40, flush=True)
    except Exception as e:
        print(f"Error printing classification_report: {e}", flush=True)
        
    print("\n" + "="*40, flush=True)
    print("CONFUSION MATRIX", flush=True)
    print("="*40, flush=True)
    try:
        cm = confusion_matrix(y_true, y_pred, labels=valid_labels)
        print(f"Labels: {valid_labels}", flush=True)
        print(cm, flush=True)
        
        # Plot Confusion Matrix using Seaborn
        import seaborn as sns
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=valid_labels, yticklabels=valid_labels)
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(f'Confusion Matrix - {args.model.split("/")[-1]} - {args.task}')
        
        cm_filename = f"confusion_matrix_{args.task}_{model_short}_{timestamp}.png"
        cm_path = output_dir / cm_filename
        plt.savefig(cm_path)
        plt.close()
        print(f"\n✓ Confusion matrix plot saved to: {cm_path}", flush=True)
        
    except Exception as e:
        print(f"Error plotting confusion_matrix: {e}", flush=True)
    
    print("="*80, flush=True)
    
    return results_df, output_path, llm


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM Inference with vLLM for Vietnamese NLI")
    
    # Model arguments
    parser.add_argument("--model", type=str, required=True,
                        help="HuggingFace model name (e.g., Qwen/Qwen2.5-3B-Instruct)")
    parser.add_argument("--model_type", type=str, default="qwen",
                        choices=["gemma", "llama", "qwen"],
                        help="Model type for prompt formatting")
    
    # Task arguments
    parser.add_argument("--task", type=str, default="vianli",
                        choices=["vianli", "vinli", "vimednli", "vlsp2021", "all"],
                        help="NLI task/dataset to run inference on (or 'all' for vianli, vinli, vimednli)")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test"],
                        help="Dataset split to use")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples to process (for testing)")
    
    # Prompt strategy arguments
    parser.add_argument("--prompt_strategy", type=str, default="zero_shot",
                        choices=["zero_shot", "few_shot"],
                        help="Prompt strategy: zero_shot or few_shot")
    parser.add_argument("--num_shots", type=int, default=3,
                        help="Number of examples per class for few-shot prompts")
    
    # vLLM arguments
    parser.add_argument("--tensor_parallel_size", type=int, default=1,
                        help="Number of GPUs for tensor parallelism")
    parser.add_argument("--gpu_memory_utilization", type=float, default=1.0,
                        help="GPU memory utilization (0.0-1.0)")
    parser.add_argument("--max_model_len", type=int, default=2048,
                        help="Max model context length")
    parser.add_argument("--quantization", type=str, default=None,
                        choices=[None, "awq", "gptq", "squeezellm", "fp8", "bitsandbytes"],
                        help="Quantization method (awq/gptq reduce ~4x VRAM)")
    parser.add_argument("--dtype", type=str, default=None,
                        choices=[None, "float16", "bfloat16", "float32"],
                        help="Model dtype (float16/bfloat16 = half precision)")
    parser.add_argument("--enforce_eager", action="store_true",
                        help="Disable CUDA graphs to save memory")
    
    # Sampling arguments
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="Sampling temperature (0.0 for greedy)")
    parser.add_argument("--top_p", type=float, default=0.9,
                        help="Top-p sampling")
    parser.add_argument("--max_tokens", type=int, default=1024,
                        help="Max tokens to generate")
    parser.add_argument("--stop_tokens", type=str, default=None,
                        help="Comma-separated stop tokens")
    
    # OpenAI API arguments
    parser.add_argument("--use_api", action="store_true",
                        help="Use OpenAI-compatible API instead of local vLLM")
    parser.add_argument("--api_key", type=str, default="EMPTY",
                        help="API Key for OpenAI client")
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1",
                        help="Base URL for OpenAI client")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="outputs/llm_preds",
                        help="Output directory for predictions")
    
    args = parser.parse_args()
    
    if args.task == 'all':
        print("\n" + "="*80)
        print("RUNNING INFERENCE ON ALL DATASETS: [vianli, vinli, vimednli]")
        print("="*80 + "\n")
        
        datasets_to_run = ['vianli', 'vinli', 'vimednli']
        llm_instance = None  # Reuse vLLM model across datasets
        
        for task in datasets_to_run:
            print(f"\n>>> STARTING DATASET: {task}")
            # Create a copy of args to modify task without affecting others
            import copy
            task_args = copy.deepcopy(args)
            task_args.task = task
            try:
                _, _, llm_instance = run_inference(task_args, llm=llm_instance)
                print(f"\n>>> FINISHED DATASET: {task}")
            except Exception as e:
                print(f"\n>>> ERROR ON DATASET {task}: {e}")
                import traceback
                traceback.print_exc()
    else:
        run_inference(args)
