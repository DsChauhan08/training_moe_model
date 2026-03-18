import os
# Optimize PyTorch memory allocator
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import gc
gc.collect()
torch.cuda.empty_cache()

import json
import shutil
import tarfile
from typing import Dict, Any

from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    TrainingArguments, 
    TrainerCallback, 
    TrainerState, 
    TrainerControl, 
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from datasets import load_dataset, Dataset, IterableDataset, Features, Value
from trl import SFTTrainer, SFTConfig
from huggingface_hub import HfApi, hf_hub_download

# =============================================================================
# 1. Global Configurations & Model Selection
# =============================================================================
MAX_SEQ_LENGTH = 1024  # Phi models handle context gracefully, 1024 is safe on 16GB VRAM

# --- CHOOSE YOUR FIGHTER ---
MODEL_ID = "microsoft/Phi-4-mini-instruct"          # The 3.8B Dense Reasoning King
# ---------------------------

HF_TOKEN = "YOUR_HF_TOKEN_HERE"  
HF_USERNAME = "YOUR_HF_USERNAME" 
CHECKPOINT_REPO = f"{HF_USERNAME}/phi-finetune-checkpoints"

api = HfApi(token=HF_TOKEN)

# =============================================================================
# 2. Stateful Resumption
# =============================================================================
def retrieve_remote_state() -> Dict[str, Any]:
    try:
        if not api.repo_exists(repo_id=CHECKPOINT_REPO, repo_type="model"):
            api.create_repo(repo_id=CHECKPOINT_REPO, private=True, repo_type="model")
            return None
            
        meta_path = hf_hub_download(repo_id=CHECKPOINT_REPO, filename="checkpoints.json", token=HF_TOKEN)
        with open(meta_path, 'r') as f: return json.load(f)
    except Exception:
        print("No valid remote state found. Initiating fresh run.")
        return None

last_state = retrieve_remote_state()

# =============================================================================
# 3. Model Initialization (Stable 4-bit)
# =============================================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=HF_TOKEN, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Hard-lock 16-bit compute for stability
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16 
)

print(f"Loading {MODEL_ID} in 4-bit...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, 
    quantization_config=bnb_config,
    device_map="auto",           
    torch_dtype=torch.float16,   
    token=HF_TOKEN,
    trust_remote_code=True
)

model.gradient_checkpointing_enable()
model = prepare_model_for_kbit_training(model)

if last_state and "latest_adapter_archive" in last_state:
    print(f"Resuming from Global Step: {last_state['global_step']}")
    archive_path = hf_hub_download(repo_id=CHECKPOINT_REPO, filename=last_state['latest_adapter_archive'], token=HF_TOKEN)
    extract_dir = "./resumed_adapters"
    if os.path.exists(extract_dir): shutil.rmtree(extract_dir)
    with tarfile.open(archive_path, "r:gz") as tar: tar.extractall(path=extract_dir)
    inner_dirs = os.listdir(extract_dir)
    target_dir = os.path.join(extract_dir, inner_dirs[0]) if inner_dirs else extract_dir
    
    model = PeftModel.from_pretrained(model, target_dir, is_trainable=True)
    shutil.rmtree(extract_dir)
else:
    print("Initializing fresh LoRA Adapters...")
    lora_config = LoraConfig(
        r=16,               # Increased to 16 to properly capture MoE expert routing nuances
        lora_alpha=16, 
        lora_dropout=0.05, 
        task_type="CAUSAL_LM",
        # THE MOE TRICK: "all-linear" automatically hunts down all dense layers AND MoE expert layers
        target_modules="all-linear",
        bias="none"
    )
    model = get_peft_model(model, lora_config)

# ==============================================================================
# 4. DATA FORMATTING
# ==============================================================================
def format_data_row(example):
    text = ""
    if not isinstance(example, dict):
        try: example = dict(example)
        except Exception: pass

    # Microsoft Phi models respond exceptionally well to standard ChatML formatting
    if 'messages' in example or 'conversations' in example:
        convs = example.get('messages', example.get('conversations', []))
        for msg in convs:
            role = msg.get('role', msg.get('from', 'user'))
            content = msg.get('content', msg.get('value', ''))
            text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
    elif 'instruction' in example and 'output' in example:
        user_text = example['instruction'] + ("\n" + example.get('input', '') if example.get('input', '') else "")
        text = f"<|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n{example['output']}<|im_end|>\n"
    else:
        text = f"<|im_start|>user\n{str(example)}<|im_end|>\n"
    
    # Safe truncation
    actual_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    tokens = actual_tokenizer.encode(text, truncation=True, max_length=MAX_SEQ_LENGTH, add_special_tokens=False)
    safe_text = actual_tokenizer.decode(tokens, skip_special_tokens=False)
    
    if not safe_text.endswith("<|im_end|>\n"): safe_text += "<|im_end|>\n"
    return {"formatted_text": safe_text}

# =============================================================================
# 5. Stream Aggregation 
# =============================================================================
def build_streaming_corpus():
    RAW_DATASETS = [
        "nohurry/Opus-4.6-Reasoning-3000x-filtered",
        "Crownelius/Opus-4.6-Reasoning-3300x",
        "ianncity/Hunter-Alpha-SFT-220000x",
        "yatin-superintelligence/White-Hat-Security-Agent-Prompts-600K",
        "dalisoft/claude-opus-4.6-high-reasoning-700x",
        "artillerywu/DeepResearch-9K",
        "nick007x/github-code-2025",
        "tandevllc/offsec_redteam_codes",
    ]
    
    def chained_generator():
        for ds_name in RAW_DATASETS:
            print(f"\n[STREAMING] Now reading from: {ds_name}")
            try:
                stream = load_dataset(ds_name, split="train", streaming=True)
                for row in stream: yield {"formatted_text": format_data_row(row)["formatted_text"]}
            except Exception as e:
                print(f"[STREAMING] Skipping {ds_name} due to error: {e}")
                continue

    features = Features({"formatted_text": Value("string")})
    return IterableDataset.from_generator(chained_generator, features=features)

train_stream = build_streaming_corpus()
if hasattr(train_stream, "_ex_iterable"): train_stream._ex_iterable.batch_size = 1000

print("Building static Eval set from Alpaca fallback...")
eval_dataset_raw = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
eval_list = [next(iter(eval_dataset_raw)) for _ in range(50)]
eval_set = Dataset.from_list(eval_list).map(format_data_row).select_columns(["formatted_text"])

# =============================================================================
# 6. Cloud Synchronization Callback
# =============================================================================
class EphemeralCloudSyncCallback(TrainerCallback):
    def __init__(self, hf_api, repo_id, sync_interval_steps=500):
        self.api = hf_api
        self.repo_id = repo_id
        self.sync_interval = sync_interval_steps
        
    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if state.global_step > 0 and state.global_step % self.sync_interval == 0:
            self._execute_atomic_sync(state, kwargs.get('model'), kwargs.get('train_dataloader'))
            
    def _execute_atomic_sync(self, state, model, dataloader):
        temp_dir = f"./temp_ckpt_step_{state.global_step}"
        archive_name = f"adapters_step_{state.global_step}.tar.gz"
        model.save_pretrained(temp_dir)
        
        try: dl_state = dataloader.state_dict() if hasattr(dataloader, 'state_dict') else {}
        except Exception: dl_state = {}

        with tarfile.open(archive_name, "w:gz") as tar: tar.add(temp_dir, arcname=os.path.basename(temp_dir))
            
        metadata = {
            "global_step": state.global_step,
            "latest_adapter_archive": archive_name,
            "dataloader_state": dl_state,
            "validation_loss": state.log_history[-1].get("eval_loss", None) if state.log_history else None
        }
        
        meta_path = "./checkpoints.json"
        with open(meta_path, "w") as f: json.dump(metadata, f, default=str)
            
        print(f"\nUploading Step {state.global_step} Archive to Hub...")
        self.api.upload_file(path_or_fileobj=archive_name, path_in_repo=archive_name, repo_id=self.repo_id, repo_type="model", token=HF_TOKEN)
        self.api.upload_file(path_or_fileobj=meta_path, path_in_repo="checkpoints.json", repo_id=self.repo_id, repo_type="model", token=HF_TOKEN)
        
        shutil.rmtree(temp_dir, ignore_errors=True)
        if os.path.exists(archive_name): os.remove(archive_name)
        if os.path.exists(meta_path): os.remove(meta_path)
        
        cache_dir = os.path.expanduser("~/.cache/huggingface/datasets")
        if os.path.exists(cache_dir): shutil.rmtree(cache_dir, ignore_errors=True)
            
        print(f"Successfully synced Step {state.global_step} to Hub and purged local disk.\n")

# =============================================================================
# 7. Hyperparameters and Execution
# =============================================================================
training_args = SFTConfig(
    output_dir="./local_dummy_out",
    per_device_train_batch_size=1, 
    gradient_accumulation_steps=8, 
    learning_rate=2e-4,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",      
    weight_decay=0.01,
    max_steps=10000,
    fp16=True,                     
    bf16=False,
    logging_steps=50,
    eval_strategy="steps",         
    eval_steps=500,
    save_strategy="no",            
    report_to="none",
    remove_unused_columns=False,
    max_length=MAX_SEQ_LENGTH,      
    packing=False,
    dataset_text_field="formatted_text" 
)

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,    
    train_dataset=train_stream,
    eval_dataset=eval_set,         
    args=training_args, 
    callbacks=[
        EphemeralCloudSyncCallback(hf_api=api, repo_id=CHECKPOINT_REPO, sync_interval_steps=500)
    ]
)

if last_state and 'dataloader_state' in last_state and last_state['dataloader_state']:
    print("Attempting to restore dataloader state...")
    try:
        dataloader = trainer.get_train_dataloader()
        if hasattr(dataloader, 'load_state_dict'):
            dataloader.load_state_dict(last_state['dataloader_state'])
    except Exception:
        pass

print("Starting Training Loop...")
trainer.train(resume_from_checkpoint=False)
