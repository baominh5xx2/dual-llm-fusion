"""
ViHLM Model: Encoder-Decoder architecture for Vietnamese NLI.
Supports hybrid (encoder+decoder), encoder-only, and decoder-only modes.
"""
import torch
import torch.nn as nn
from transformers import (
    AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType

from src.fusion import (
        InferSentFusion, GatedFusion, CrossAttentionFusion, SelfAttentionFusion,
        MaxPoolingFusion, MeanPoolingFusion, WeightedSumFusion, ConcatFusion, MLPFusion,
        MixtureOfExpertsFusion, GroupedQueryAttentionFusion, FlashAttentionFusion
    )
from src.pooling import PoolingStrategy
from src.config import ENCODER_MODEL as DEFAULT_ENCODER_MODEL, DECODER_MODEL as DEFAULT_DECODER_MODEL

class ViHLM(nn.Module):
    """
    Enhanced ViDeBERTa-base + LoRA Qwen3-4B for Vietnamese NLI
    """
    
    FUSION_METHODS = [
        'concat', 'infersent', 'gated', 'cross_attention', 'self_attention',
        'max_pooling', 'mean_pooling', 'weighted_sum', 'mlp',
        'mixture_of_experts', 'grouped_query_attention', 'flash_attention'
    ]
    ENCODER_POOLING = ['mean', 'max', 'cls', 'last'] 
    DECODER_POOLING = ['mean', 'max', 'last'] 
    
    # Methods that natively support different input dimensions (No external projection needed)
    NO_PROJ_METHODS = [
        'concat', 'mlp', 'mixture_of_experts', 'gated', 'cross_attention',
        'grouped_query_attention', 'flash_attention'
    ]

    def __init__(
        self,
        num_labels=3,
        lora_rank=16,
        dropout_rate=0.1,
        fusion_method='concat',
        encoder_pooling='mean',
        decoder_pooling='mean',
        num_heads=2,
        num_heads_self_attention=2,
        num_kv_groups=1,
        min_head_dim=32,
        moe_num_experts=4,
        moe_top_k=2,
        moe_noise_std=1.0,
        moe_aux_loss_weight=0.01,
        encoder_model=None,
        decoder_model=None
    ):
        super().__init__()
        
        if fusion_method not in self.FUSION_METHODS:
            raise ValueError(f"fusion_method must be one of {self.FUSION_METHODS}")
        
        self.fusion_method = fusion_method
        
        # ============ Backbones ============
        encoder_model_name = encoder_model or DEFAULT_ENCODER_MODEL
        decoder_model_name = decoder_model or DEFAULT_DECODER_MODEL
        
        # Encoder: ViDeBERTa-base
        self.encoder = AutoModel.from_pretrained(
            encoder_model_name,
            trust_remote_code=True
        )
        encoder_hidden = self.encoder.config.hidden_size  # 768
        self.encoder_hidden = encoder_hidden  # Store for FLOPs calculation
        
        # Decoder: Qwen3-4B-Instruct with 4-bit quantization
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        base_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_model_name,
            quantization_config=quantization_config,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
        
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=dropout_rate,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        self.decoder = get_peft_model(base_decoder, lora_config)
        decoder_hidden = self.decoder.config.hidden_size  # ~3072
        self.decoder_hidden = decoder_hidden  # Store for FLOPs calculation
        
        # ============ Pooling ============
        self.encoder_pooler = PoolingStrategy(method=encoder_pooling)
        self.decoder_pooler = PoolingStrategy(method=decoder_pooling)
        
        # ============ Alignment & Fusion Strategy ============
        fusion_output_dim = encoder_hidden
        
        if self.fusion_method in self.NO_PROJ_METHODS:
            # GROUP 1: Dimension-Agnostic Methods (no external projection needed)
            self.decoder_proj = nn.Identity()
            
            if fusion_method == 'concat':
                # Concat: [u; v] -> Output dim defined by user, usually projected down
                self.fusion = ConcatFusion(encoder_hidden, decoder_hidden, fusion_output_dim, dropout_rate)
                
            elif fusion_method == 'mlp':
                self.fusion = MLPFusion(encoder_hidden, decoder_hidden, fusion_output_dim, dropout_rate=dropout_rate)
                
            elif fusion_method == 'gated':
                self.fusion = GatedFusion(encoder_hidden, decoder_hidden, fusion_output_dim, dropout_rate)
                
            elif fusion_method == 'mixture_of_experts':
                self.fusion = MixtureOfExpertsFusion(
                    encoder_hidden, decoder_hidden, fusion_output_dim, 
                    num_experts=moe_num_experts, top_k=moe_top_k, 
                    noise_std=moe_noise_std, dropout_rate=dropout_rate
                )
                self.moe_aux_loss_weight = moe_aux_loss_weight
                
            elif fusion_method == 'cross_attention':
                # Query=Encoder(768), KV=Decoder(3072)
                self.fusion = CrossAttentionFusion(
                    input_dim_q=encoder_hidden, 
                    input_dim_kv=decoder_hidden, 
                    output_dim=fusion_output_dim, 
                    num_heads=num_heads, 
                    min_head_dim=min_head_dim,
                    dropout_rate=dropout_rate
                )
                
            elif fusion_method == 'grouped_query_attention':
                # GQA: Query=Encoder(768), KV=Decoder(3072)
                self.fusion = GroupedQueryAttentionFusion(
                    input_dim_q=encoder_hidden,
                    input_dim_kv=decoder_hidden,
                    output_dim=fusion_output_dim,
                    num_heads=num_heads,
                    num_kv_groups=num_kv_groups,
                    dropout_rate=dropout_rate
                )
                
            elif fusion_method == 'flash_attention':
                # Flash Attention: Query=Encoder(768), KV=Decoder(3072)
                self.fusion = FlashAttentionFusion(
                    input_dim_q=encoder_hidden,
                    input_dim_kv=decoder_hidden,
                    output_dim=fusion_output_dim,
                    num_heads=num_heads,
                    dropout_rate=dropout_rate
                )

        else:
            # GROUP 2: Dimension-Sensitive Methods (require projection to same dim)
            self.decoder_proj = nn.Linear(decoder_hidden, encoder_hidden, bias=False)
            common_dim = encoder_hidden
            
            if fusion_method == 'infersent':
                self.fusion = InferSentFusion(common_dim, fusion_output_dim, dropout_rate)
                
            elif fusion_method == 'max_pooling':
                self.fusion = MaxPoolingFusion(common_dim, fusion_output_dim, dropout_rate)
                
            elif fusion_method == 'mean_pooling':
                self.fusion = MeanPoolingFusion(common_dim, fusion_output_dim, dropout_rate)
                
            elif fusion_method == 'weighted_sum':
                self.fusion = WeightedSumFusion(common_dim, fusion_output_dim, dropout_rate)
                
            elif fusion_method == 'self_attention':
                self.fusion = SelfAttentionFusion(common_dim, fusion_output_dim, num_heads_self_attention, dropout_rate, min_head_dim=min_head_dim)

        # ============ Classifier ============
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(fusion_output_dim, 768),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_labels)
        )
        
        self._init_weights()
        self.num_labels = num_labels

    def _init_weights(self):
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        
        # Only init decoder_proj if it's a Linear layer (not Identity)
        if isinstance(self.decoder_proj, nn.Linear):
            nn.init.xavier_uniform_(self.decoder_proj.weight)

    def forward(
        self,
        input_ids_enc,
        attention_mask_enc,
        input_ids_dec,
        attention_mask_dec,
        labels=None,
    ):
        # 1. Encoder Forward
        enc_out = self.encoder(input_ids=input_ids_enc, attention_mask=attention_mask_enc)
        z_enc = self.encoder_pooler(enc_out.last_hidden_state, attention_mask_enc) # (B, 768)
        
        # 2. Decoder Forward (4-bit quantized)
        dec_out = self.decoder(input_ids=input_ids_dec, attention_mask=attention_mask_dec, output_hidden_states=True)
        # Cast to float32 for 4-bit quantized decoder
        dec_hidden = dec_out.hidden_states[-1].float()
        z_dec = self.decoder_pooler(dec_hidden, attention_mask_dec) # (B, 3072)
        
        # 3. Alignment Logic
        z_enc = z_enc.float()
        
        if self.fusion_method in self.NO_PROJ_METHODS:
            # Pass raw vector (3072) directly to smart fusion layers
            z_dec_ready = z_dec
        else:
            # Project to 768 for dumb fusion layers
            z_dec_ready = self.decoder_proj(z_dec)
        
        # 4. Fusion
        moe_aux_loss = None
        
        if self.fusion_method == 'mixture_of_experts':
            fusion_output, moe_aux_loss = self.fusion(z_enc, z_dec_ready)
        else:
            fusion_output = self.fusion(z_enc, z_dec_ready)
            
        # 5. Classification
        logits = self.classifier(fusion_output)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            main_loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
            
            if moe_aux_loss is not None:
                loss = main_loss + (moe_aux_loss * self.moe_aux_loss_weight)
            else:
                loss = main_loss

        return {
            "logits": logits,
            "loss": loss,
            "fusion_output": fusion_output
        }


class EncoderOnlyModel(nn.Module):
    """
    Encoder-only model for Vietnamese NLI (e.g., ViDeBERTa, PhoBERT).
    Uses the model's built-in classification head via AutoModelForSequenceClassification.
    """
    
    ENCODER_POOLING = ['mean', 'max', 'cls', 'last']
    
    def __init__(
        self,
        num_labels=3,
        dropout_rate=0.1,
        encoder_pooling='mean',
        encoder_model=None
    ):
        super().__init__()
        
        encoder_model_name = encoder_model or DEFAULT_ENCODER_MODEL

        self.encoder = AutoModelForSequenceClassification.from_pretrained(
            encoder_model_name,
            num_labels=num_labels,
            trust_remote_code=True
        )
        encoder_hidden = self.encoder.config.hidden_size  # typically 768
        
        self.num_labels = num_labels
        self.encoder_hidden = encoder_hidden
    
    def forward(
        self,
        input_ids_enc,
        attention_mask_enc,
        labels=None,
    ):
        # Direct forward through encoder with built-in classification head
        output = self.encoder(
            input_ids=input_ids_enc, 
            attention_mask=attention_mask_enc,
            labels=labels
        )
        
        return {
            "logits": output.logits,
            "loss": output.loss if labels is not None else None,
            "encoder_output": None  # No separate encoder output
        }


class DecoderOnlyModel(nn.Module):
    """
    Decoder-only model for Vietnamese NLI (e.g., Qwen3, Llama).
    Uses decoder backbone with LoRA, pooling, and a single linear classifier.
    """
    
    DECODER_POOLING = ['mean', 'max', 'last']
    
    def __init__(
        self,
        num_labels=3,
        lora_rank=16,
        dropout_rate=0.1,
        decoder_pooling='mean',
        decoder_model=None
    ):
        super().__init__()
        
        decoder_model_name = decoder_model or DEFAULT_DECODER_MODEL

        # Decoder with 4-bit quantization
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        
        base_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_model_name,
            quantization_config=quantization_config,
            device_map="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True
        )
        
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=64,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=dropout_rate,
            bias="none",
            task_type=TaskType.CAUSAL_LM
        )
        self.decoder = get_peft_model(base_decoder, lora_config)
        decoder_hidden = self.decoder.config.hidden_size  # typically ~3072
        
        self.decoder_pooler = PoolingStrategy(method=decoder_pooling)

        # Single linear classifier: decoder_hidden -> num_labels
        self.classifier = nn.Linear(decoder_hidden, num_labels)
        
        self._init_weights()
        self.num_labels = num_labels
        self.decoder_hidden = decoder_hidden
    
    def _init_weights(self):
        nn.init.xavier_uniform_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.zeros_(self.classifier.bias)
    
    def forward(
        self,
        input_ids_dec,
        attention_mask_dec,
        labels=None,
    ):
        # 1. Decoder Forward (4-bit quantized)
        dec_out = self.decoder(
            input_ids=input_ids_dec, 
            attention_mask=attention_mask_dec, 
            output_hidden_states=True
        )
        # Cast to float32 for 4-bit quantized decoder
        dec_hidden = dec_out.hidden_states[-1].float()
        z_dec = self.decoder_pooler(dec_hidden, attention_mask_dec)  # (B, decoder_hidden)
        
        # 3. Classification (single fully connected layer)
        logits = self.classifier(z_dec)
        
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))
        
        return {
            "logits": logits,
            "loss": loss,
            "decoder_output": z_dec
        }
