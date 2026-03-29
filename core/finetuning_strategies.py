# =============================================================================================
# IMPORTS - STANDARD LIBRARY
# =============================================================================================
import os
import gc
import json
import logging
import sys
from pathlib import Path

# =============================================================================================
# IMPORTS - THIRD PARTY
# =============================================================================================
# Deep Learning
import torch
from torch.utils.data import Dataset, DataLoader

# Transformers & PEFT
import transformers
import peft
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments
)
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
    prepare_model_for_kbit_training
)

from transformers import BitsAndBytesConfig, EarlyStoppingCallback

# Data & Utils
import polars as pl
from huggingface_hub import login
import wandb
import numpy as np
import numpy as np

from utils.global_variables import (
    PROJECT_NAME,
    PROJECT_PATH,
    DATASET_ARTEFACT_NAME,
    DATASET_ARTEFACT_VERSION,
    BATCH_SIZE,
    GRAD_ACCUM,
    EPOCHS,
    LOGGING_STEPS,
    WEIGHT_DECAY,
    WARMUP_STEPS,
    GRADIENT_CHECKPOINTING,
    REPORT_TO,
    LOGGING_STRATEGY,
    EVALUATION_STRATEGY,
    SAVE_STRATEGY,
    FP16,
    BF16,
    TF32,
    DATALOADER_NUM_WORKERS,
    DATALOADER_PIN_MEMORY,
    OPTIM,
    LOAD_BEST_MODEL,
    GREATER_IS_BETTER,
    METRIC_FOR_BEST_MODEL,
    MAX_LENGTH,
    TRAIN_SPLIT
)
# =============================================================================================
# ENVIRONMENT SETUP
# =============================================================================================
# Configurar variáveis de ambiente
os.environ["WANDB_CONSOLE"] = "off"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Autenticação
WANDB_API_KEY = ""
HUGGINGFACE_HUB_TOKEN = ""

os.environ["WANDB_API_KEY"] = WANDB_API_KEY
os.environ["HUGGINGFACE_HUB_TOKEN"] = HUGGINGFACE_HUB_TOKEN

# Login no Hugging Face
login(token=HUGGINGFACE_HUB_TOKEN)
# =============================================================================================
# LOGGING SETUP
# =============================================================================================
RESET  = "\033[0m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
COLORS = {
    "DEBUG":    "\033[36m",
    "INFO":     "\033[32m",
    "WARNING":  "\033[33m",
    "ERROR":    "\033[31m",
    "CRITICAL": "\033[41m",
}
ICONS = {
    "DEBUG":    "·",
    "INFO":     "✔",
    "WARNING":  "⚠",
    "ERROR":    "✖",
    "CRITICAL": "☠",
}

class ColorFormatter(logging.Formatter):
    def format(self, record):
        color = COLORS.get(record.levelname, "")
        icon  = ICONS.get(record.levelname, "•")
        ts    = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        return (
            f"{DIM}{ts}{RESET} "
            f"{color}{BOLD}{icon} [{record.levelname:<8}]{RESET} "
            f"{DIM}[{record.name}]{RESET} "
            f"{record.getMessage()}"
        )

logging.basicConfig(
    level=logging.INFO,
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("training.log", encoding="utf-8"),
    ]
)
logging.getLogger().handlers[0].setFormatter(ColorFormatter())  # console colorido
logging.getLogger().handlers[1].setFormatter(                   # arquivo sem cor
    logging.Formatter("%(asctime)s [%(levelname)-8s] [%(name)s] %(message)s",
                      datefmt="%Y-%m-%d %H:%M:%S")
)

logger = logging.getLogger("Fine-Tuning-Pipeline")

# =============================================================================================
# DEVICE CONFIGURATION
# =============================================================================================
def setup_device():
    """
    Configura e retorna o dispositivo apropriado para treinamento.
    Prioridade: CUDA > MPS (Apple Silicon) > CPU
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = torch.cuda.get_device_name(0)
        logger.info(f"Usando dispositivo: CUDA ({device_name})")
        logger.info(f"  VRAM disponível: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
    elif torch.backends.mps.is_available():
        # Configuração específica para Apple Silicon
        os.environ['PYTORCH_MPS_HIGH_WATERMARK_RATIO'] = '0.0'
        device = torch.device("mps")
        logger.info("Usando dispositivo: MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        logger.warning("Usando dispositivo: CPU (treinamento será lento)")
    
    return device

DEVICE = setup_device()

# =============================================================================================
# UTILITY FUNCTIONS
# =============================================================================================
def get_versions():
    """Retorna dicionário com versões das bibliotecas principais"""
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else None,
    }

def log_dataset_artifact(dataset_path: str, name="dataset:v0-initial"):
    wandb.init(
        name=name,
        project="geo-nlq-to-sql",
        job_type="upload-dataset",
        group="dataset/geo-nlq-br"
    )
    artifact = wandb.Artifact(
        name="geo-nlq-dataset",
        type="dataset",
        description="GeoNLQ2SQL Brazilian Dataset",
        metadata={
            "format": "parquet",
            "language": "pt-BR",
            "dataset_size": 4900,
            "schema": [
                {"name": "id", "dtype": "int64"},
                {"name": "question", "dtype": "string"},
                {"name": "territorial_division", "dtype": "string"},
                {"name": "level", "dtype": "string"},
                {"name": "geospatial_functions", "dtype": "string"},
                {"name": "sql_code", "dtype": "string"},
                {"name": "source", "dtype": "string"}
            ]
        }
    )

    artifact.add_file(dataset_path)
    wandb.log_artifact(artifact)
    wandb.finish()
                       
def download_model_from_wandb(
        project: str,
        artifact_name: str,
        version: str = "latest",
        download_dir: str = "./downloaded_models"
):
    
    logger.info(f"Baixando modelo do W&B: {artifact_name}:{version}")
    
    # Inicializa a API do W&B
    api = wandb.Api()
    
    # Constrói o caminho completo do artefato
    artifact_path = f"{project}/{artifact_name}:{version}"
    
    # Baixa o artefato
    artifact = api.artifact(artifact_path, type="model")
    artifact_dir = artifact.download(root=download_dir)
    
    logger.info(f"Modelo baixado em: {artifact_dir}")
    
    return artifact_dir

def save_training_artifacts(
        trainer,
        tokenizer,
        output_dir: str,
        metadata: dict | None = None
): 
    os.makedirs(output_dir, exist_ok=True)
    
    model_to_save = trainer.model
    model_to_save.save_pretrained(output_dir)
    
    tokenizer.save_pretrained(output_dir)
    
    if trainer.state.log_history:
        metrics_path = os.path.join(output_dir, "training_metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(trainer.state.log_history, f, indent=2)
    
    trainer_state_path = os.path.join(output_dir, "trainer_state.json")
    trainer.state.save_to_json(trainer_state_path)
    
    training_args_bin_path = os.path.join(output_dir, "training_args.bin")
    torch.save(trainer.args, training_args_bin_path)
    
    if wandb.run is not None:
        artifact_name = (
            f"{metadata.get('model_name')}"
            f"_{metadata.get('peft_type')}"
            f"_{metadata.get('experiment_version')}"
        )
        artifact = wandb.Artifact(
            name        = artifact_name,
            type        = "model",
            description = f"Model trained with {metadata.get('dataset_partition')} dataset partition.",
            metadata    = metadata
        )
        artifact.add_dir(output_dir)
        wandb.log_artifact(artifact)
        artifact.wait()
    else:
        logger.warning("W&B não está ativo. O modelo foi salvo apenas localmente.")
    
    return output_dir

def safe_config_to_dict(config) -> dict:
    """Converte PeftConfig para dict serializável (sem objetos não-JSON)."""
    try:
        raw = config.to_dict() if hasattr(config, "to_dict") else vars(config)
    except Exception:
        return {}

    result = {}
    for k, v in raw.items():
        try:
            json.dumps(v)   # testa se é serializável
            result[k] = v
        except (TypeError, ValueError):
            result[k] = str(v)   # converte enums, sets, etc.

    return result

def cleanup_wandb_run(delete_run=False):
    try:
        if wandb.run is not None:
            run_id = wandb.run.id
            run_name = wandb.run.name
            project = wandb.run.project
            entity = wandb.run.entity
            
            if delete_run:
                logger.warning(f"Deletando run '{run_name}' (ID: {run_id}) do W&B...")
                
                # Marca o run como failed antes de deletar
                wandb.run.finish(exit_code=1)
                
                # Deleta o run usando a API do W&B
                api = wandb.Api()
                try:
                    run_path = f"{entity}/{project}/{run_id}"
                    run = api.run(run_path)
                    run.delete()
                    logger.info(f"Run '{run_name}' deletado com sucesso!")
                except Exception as e:
                    logger.error(f"Erro ao deletar run via API: {e}")
            else:
                logger.info(f"Finalizando run '{run_name}'...")
                wandb.finish()   
    except Exception as e:
        logger.error(f"Erro ao limpar W&B: {e}", exc_info=True)
        # Força finalização mesmo com erro
        try:
            wandb.finish()
        except:
            pass
        
def train_model(
        model,
        train_dataset,
        val_dataset,
        tokenizer,
        custom_training_args,
        load_best_model_at_end=False
):
    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=2,
        early_stopping_threshold=0.0001
    )
    
    training_args = TrainingArguments(
        output_dir=custom_training_args.get("checkpoints_dir"),
        num_train_epochs=custom_training_args.get("epochs"),
        per_device_train_batch_size=custom_training_args.get("batch_size"),
        per_device_eval_batch_size=custom_training_args.get("batch_size"),
        gradient_accumulation_steps=custom_training_args.get("grad_accum"),
        warmup_steps=custom_training_args.get("warmup_steps"),
        weight_decay=custom_training_args.get("weight_decay"),
        logging_dir=custom_training_args.get("logs_dir"),
        logging_steps=custom_training_args.get("logging_steps"),
        eval_strategy=custom_training_args.get("eval_strategy"),
        save_strategy=custom_training_args.get("save_strategy"),
        fp16=custom_training_args.get("fp16"),
        bf16=custom_training_args.get("bf16"),
        tf32=custom_training_args.get("tf32"),
        dataloader_num_workers=custom_training_args.get("dataloader_num_workers"),
        dataloader_pin_memory=custom_training_args.get("dataloader_pin_memory"),
        optim=custom_training_args.get('optim'),
        gradient_checkpointing=custom_training_args.get("gradient_checkpointing"),
        load_best_model_at_end=custom_training_args.get("load_best_model_at_end"),
        report_to=custom_training_args.get("report_to"),
        logging_strategy=custom_training_args.get("logging_strategy"),
        run_name=custom_training_args.get("run_name"),
        metric_for_best_model=custom_training_args.get("metric_for_best_model"),
        greater_is_better=custom_training_args.get("greater_is_better")
    )

    data_collator = OptimizedDataCollator(tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        callbacks=[early_stopping]
    )
    print(f"Device used: {next(trainer.model.parameters()).device}")
    trainer.train()

    return trainer

class Text2SQLDataset(Dataset):
    def __init__(self, data: pl.DataFrame, tokenizer, max_length=512):
        self.tokenizer  = tokenizer
        self.max_length = max_length

        # Converte uma única vez — elimina overhead do Polars no __getitem__
        questions  = data["question"].to_list()
        divisions  = data["territorial_division"].to_list()
        sqls       = data["sql_code"].to_list()

        eos = tokenizer.eos_token

        # Monta todos os textos de uma vez e tokeniza em batch
        texts = [
            f"Pergunta: {q}" + (f" [Divisão: {d}]" if d else "") + f"\nSQL: {s}{eos}"
            for q, d, s in zip(questions, divisions, sqls)
        ]

        encodings = tokenizer(
            texts,
            max_length=max_length,
            truncation=True,
            padding=False,
        )

        # Armazena como listas Python simples — acesso O(1) no __getitem__
        self.input_ids      = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        ids  = torch.tensor(self.input_ids[idx],      dtype=torch.long)
        mask = torch.tensor(self.attention_mask[idx], dtype=torch.long)
        return {
            "input_ids":      ids,
            "attention_mask": mask,
            "labels":         ids.clone(),  # CausalLM: labels = input_ids
        }

class OptimizedDataCollator:
    def __init__(self, tokenizer, padding=True, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.padding = padding
        self.pad_to_multiple_of = pad_to_multiple_of
    
    def __call__(self, features):
        input_ids = [f['input_ids'] for f in features]
        attention_mask = [f['attention_mask'] for f in features]
        labels = [f['labels'] for f in features]
        
        # PADDING DINÂMICO
        max_input_len = max(len(ids) for ids in input_ids)
        max_label_len = max(len(lbl) for lbl in labels)
        
        # Otimização para Tensor Cores (múltiplos de 8)
        if self.pad_to_multiple_of:
            max_input_len = ((max_input_len + self.pad_to_multiple_of - 1) 
                            // self.pad_to_multiple_of * self.pad_to_multiple_of)
            max_label_len = ((max_label_len + self.pad_to_multiple_of - 1) 
                            // self.pad_to_multiple_of * self.pad_to_multiple_of)
        
        padded_input_ids = []
        padded_attention_mask = []
        padded_labels = []
        
        # Define o ID de preenchimento com fallback para 0 se for None
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        
        for ids, mask, lbl in zip(input_ids, attention_mask, labels):
            # 1. Padding de inputs
            pad_len_input = max_input_len - len(ids)
            padded_input_ids.append(
                torch.cat([ids, torch.full((pad_len_input,), pad_id, dtype=torch.long)])
            )
            padded_attention_mask.append(
                torch.cat([mask, torch.zeros(pad_len_input, dtype=torch.long)])
            )
            
            # 2. Padding de labels (-100 é o ignore_index padrão do PyTorch)
            pad_len_label = max_label_len - len(lbl)
            padded_labels.append(
                torch.cat([lbl, torch.full((pad_len_label,), -100, dtype=torch.long)])
            )
        
        return {
            'input_ids': torch.stack(padded_input_ids),
            'attention_mask': torch.stack(padded_attention_mask),
            'labels': torch.stack(padded_labels)
        }
    
def prepare_data(df: pl.DataFrame, tokenizer, train_split, max_length):
    n_train = int(len(df) * train_split)
    train_data = df[:n_train]
    val_data = df[n_train:]
    
    # Note que aqui mudamos para max_length, combinando com o __init__ da classe
    train_dataset = Text2SQLDataset(
        train_data, 
        tokenizer, 
        max_length=max_length
    )
    val_dataset = Text2SQLDataset(
        val_data, 
        tokenizer, 
        max_length=max_length
    )
    
    return train_dataset, val_dataset

# =============================================================================================
# CONFIG BUILDERS
# =============================================================================================
_ATTENTION_MODULES = ["q_proj", "v_proj"]
_FFN_MODULES       = ["gate_proj", "up_proj", "down_proj"]
_ALL_MODULES       = _ATTENTION_MODULES + _FFN_MODULES

def get_lora_config(base_model_name):
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        target_modules=_ATTENTION_MODULES,
        inference_mode=False
    )
# =============================================================================================
# MODEL FACTORIES
# =============================================================================================

def _load_tokenizer(base_model_name):
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer
    
def _build_model(base_model_name, config):
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        device_map=None,
        attn_implementation="eager",
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model, safe_config_to_dict(config)


def create_lora_model(base_model_name, **kwargs):
    return _build_model(base_model_name, get_lora_config(base_model_name))

# =============================================================================================
# PARAMETERS
# =============================================================================================
MODELS = ["meta-llama/Llama-3.1-8B-Instruct"]

PEFT_METHODS = ["lora"]

PEFT_FACTORY = {
    "lora":   create_lora_model
}

EXPERIMENT_VERSION = "v0"

EXPERIMENTS = {
    "v0": {"dataset_partition": "base_dataset"}
}
# =============================================================================================
# HELPERS
# =============================================================================================

def _run_name(model_name: str, peft_type: str, version: str) -> str:
    """ex: Llama-3.1-8B-Instruct_lora_v0"""
    return f"{model_name}_{peft_type}_{version}"

# =============================================================================================
# MAIN
# =============================================================================================
def main():    
    cleanup_wandb_run(delete_run=False)

    dataset_partition = EXPERIMENTS[EXPERIMENT_VERSION]["dataset_partition"]
    libs_versions     = get_versions()

    logger.info(f"{'='*80}")
    logger.info(f"  PIPELINE START  |  experiment={EXPERIMENT_VERSION}  |  partition={dataset_partition}")
    logger.info(f"  Models  : {MODELS}")
    logger.info(f"  Methods : {PEFT_METHODS}")
    logger.info(f"{'='*80}\n")

    for base_model in MODELS:
        model_name = base_model.split("/")[1]

        # Tokenizer é compartilhado entre todos os métodos do mesmo modelo
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token    = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "right"
        
        for peft_type in PEFT_METHODS:
            run_id   = _run_name(model_name, peft_type, EXPERIMENT_VERSION)
            model    = None
            trainer  = None

            logger.info(f"\n{'─'*80}")
            logger.info(f"  ▶  {run_id}")
            logger.info(f"{'─'*80}\n")

            try:
                # ------------------------------------------------------------------
                # W&B — grupo por modelo > peft_type, run nomeada com run_id
                # ------------------------------------------------------------------
                wandb.init(
                    project  = PROJECT_NAME,
                    name     = run_id,
                    group    = f"{model_name}/{peft_type}",   # MODEL > PEFT_TYPE > RUN
                    tags     = [EXPERIMENT_VERSION, model_name, peft_type, dataset_partition],
                    reinit   = True,
                    job_type = "train",
                    config   = {
                        "base_model":          base_model,
                        "model_name":          model_name,
                        "peft_type":           peft_type,
                        "experiment_version":  EXPERIMENT_VERSION,
                        "dataset_partition":   dataset_partition,
                        "epochs":              EPOCHS,
                        "batch_size":          BATCH_SIZE,
                        "grad_accum":          GRAD_ACCUM,
                        "warmup_steps":        WARMUP_STEPS,
                        "weight_decay":        WEIGHT_DECAY,
                        "optim":               OPTIM,
                        "bf16":                BF16,
                        "fp16":                FP16,
                        "tf32":                TF32,
                        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
                        "transformers_version": libs_versions.get("transformers"),
                        "torch_version":        libs_versions.get("torch"),
                        "cuda_version":         libs_versions.get("cuda"),
                        "python_version":       libs_versions.get("python"),
                    }
                )
                # ------------------------------------------------------------------
                # Dataset
                # ------------------------------------------------------------------
                logger.info("Loading dataset from W&B...")
                dataset_artifact = wandb.use_artifact(f"{DATASET_ARTEFACT_NAME}:{DATASET_ARTEFACT_VERSION}")
                dataset_path     = dataset_artifact.file()

                df = pl.scan_parquet(dataset_path, hive_partitioning=True).collect()
                if dataset_partition != "all":
                    df = df.filter(pl.col("source") == dataset_partition)

                df_shuffled = df.sample(fraction=1.0, shuffle=True, seed=42)
                train_dataset, val_dataset = prepare_data(
                    df_shuffled,
                    tokenizer,
                    TRAIN_SPLIT,
                    MAX_LENGTH
                )
                total_steps = (len(train_dataset) // BATCH_SIZE) * EPOCHS // GRAD_ACCUM

                logger.info(f"Dataset: {len(train_dataset)} train | {len(val_dataset)} val | {total_steps} steps")
                
                # ------------------------------------------------------------------
                # Modelo
                # ------------------------------------------------------------------
                factory = PEFT_FACTORY[peft_type]
                model, model_config_dict = factory(base_model, total_steps=total_steps)
                wandb.config.update(model_config_dict, allow_val_change=True)
                
                # ------------------------------------------------------------------
                # Treino
                # ------------------------------------------------------------------
                output_dir = f"{PROJECT_PATH}/models/{model_name}/{peft_type}/{EXPERIMENT_VERSION}"
                os.makedirs(output_dir, exist_ok=True)
                
                custom_training_args = {
                    "checkpoints_dir":        f"{output_dir}/checkpoints",
                    "epochs":                 EPOCHS,
                    "batch_size":             BATCH_SIZE,
                    "grad_accum":             GRAD_ACCUM,
                    "warmup_steps":           WARMUP_STEPS,
                    "weight_decay":           WEIGHT_DECAY,
                    "logs_dir":               f"{output_dir}/logs",
                    "logging_steps":          LOGGING_STEPS,
                    "eval_strategy":          EVALUATION_STRATEGY,
                    "save_strategy":          SAVE_STRATEGY,
                    "fp16":                   FP16,
                    "bf16":                   BF16,
                    "tf32":                   TF32,
                    "gradient_checkpointing": GRADIENT_CHECKPOINTING,
                    "dataloader_num_workers": DATALOADER_NUM_WORKERS,
                    "dataloader_pin_memory":  DATALOADER_PIN_MEMORY,
                    "optim":                  OPTIM,
                    "load_best_model_at_end": LOAD_BEST_MODEL,
                    "report_to":              REPORT_TO,
                    "logging_strategy":       LOGGING_STRATEGY,
                    "run_name":               run_id,
                    "metric_for_best_model": METRIC_FOR_BEST_MODEL,
                    "greater_is_better": GREATER_IS_BETTER
                }
                
                logger.info("Starting training...")
                trainer = train_model(
                    model,
                    train_dataset,
                    val_dataset,
                    tokenizer,
                    custom_training_args,
                    LOAD_BEST_MODEL
                )
                
                # ------------------------------------------------------------------
                # Artefatos — nome = run_id (ex: Llama-3.1-8B-Instruct_lora_v0)
                # ------------------------------------------------------------------
                artifact_metadata = {
                    # identificação
                    "run_id": run_id,
                    "base_model": base_model,
                    "model_name": model_name,
                    "peft_type": peft_type,
                    "experiment_version": EXPERIMENT_VERSION,
                    "dataset_partition": dataset_partition,
                    # dados
                    "train_samples": len(train_dataset),
                    "val_samples": len(val_dataset),
                    "total_steps": total_steps,
                    # libs
                    "transformers_version": libs_versions.get("transformers"),
                    "torch_version": libs_versions.get("torch"),
                    "cuda_version": libs_versions.get("cuda"),
                    "python_version": libs_versions.get("python"),
                }
                artifact_metadata.update(custom_training_args)
                
                logger.info(f"Saving artifacts as '{run_id}'...")
                artifact_dir = f"{output_dir}/artifacts"
                save_training_artifacts(
                    trainer     = trainer,
                    tokenizer   = tokenizer,
                    output_dir  = artifact_dir,
                    metadata    = artifact_metadata,
                )

                logger.info(f"✔ {run_id} — concluído. Artefatos em: {artifact_dir}\n")
            except KeyboardInterrupt:
                logger.warning(f"Pipeline interrompido pelo usuário em {run_id}")
                cleanup_wandb_run(delete_run=True)
                raise

            except Exception as e:
                logger.error(f"Erro em {run_id}: {e}", exc_info=True)
                cleanup_wandb_run(delete_run=True)
                logger.info("Continuando para o próximo...\n")

            finally:
                try:
                    if trainer is not None:
                        trainer.model = None
                        trainer.train_dataset = None
                        trainer.eval_dataset = None
                        trainer.data_collator = None
                        trainer.optimizer = None
                        trainer.lr_scheduler = None
                        trainer.callback_handler = None
                        del trainer

                    if model is not None:
                        del model

                    del train_dataset, val_dataset

                    gc.collect()

                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                    torch.cuda.synchronize()

                    print("allocated after cleanup:",
                          torch.cuda.memory_allocated()/1e9)

                except Exception as cleanup_error:
                    logger.warning(f"Erro no cleanup de {run_id}: {cleanup_error}")

                if wandb.run is not None:
                    wandb.finish()
                    
    logger.info(f"\n{'='*80}")
    logger.info(f"  PIPELINE COMPLETO  |  experimento={EXPERIMENT_VERSION}")
    logger.info(f"{'='*80}\n")

# =============================================================================================
# EXECUTION
# =============================================================================================
if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.warning("Training pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error in training pipeline: {e}", exc_info=True)
        sys.exit(1)