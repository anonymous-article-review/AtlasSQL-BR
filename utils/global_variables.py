from pathlib import Path
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"

with open(CONFIG_PATH, 'r') as f:
    config = yaml.safe_load(f)

#----------------------------------------------------------------------------------------------------------------
# DATASET PARAMETERS
#----------------------------------------------------------------------------------------------------------------
DATASET_TYPE =  config["dataset"]["type"]
DATASET_FULL_NAME = f"{PROJECT_ROOT}/data/{config['dataset']['full']}"

#----------------------------------------------------------------------------------------------------------------
# TF-IDF PARAMETERS
#----------------------------------------------------------------------------------------------------------------
TF_IDF_MATRIX_NAME = f"{PROJECT_ROOT}/data/{config['tf_idf_matrix']['name']}.{config['tf_idf_matrix']['type']}"
TF_IDF_FEATURES_NAME = f"{PROJECT_ROOT}/data/{config['tf_idf_features']['name']}.{config['tf_idf_features']['type']}"

#----------------------------------------------------------------------------------------------------------------
# DATA AUGMENTATION PARAMETERS
#----------------------------------------------------------------------------------------------------------------
TRANSLATOR_MODEL = config['data_aug_params']['translator_model']
UNMASKER_MODEL = config['data_aug_params']['unmasker_model']
NLP_VOCAB = config['data_aug_params']['nlp_vocab']
NLP_LANGUAGE = config['data_aug_params']['nlp_language']
SRC_LANG = config['data_aug_params']['src_lang']
TGT_LANG = config['data_aug_params']['tgt_lang']

#----------------------------------------------------------------------------------------------------------------
# FINETUNING PARAMETERS
#----------------------------------------------------------------------------------------------------------------
ARTIFACT_PATH = f"{PROJECT_ROOT}/{config['finetuning_params']['artifact_path']}"
BASE_MODEL = config['finetuning_params']['base_model']
PFET_NAME = config['finetuning_params']['peft_name']
EPOCHS = config['finetuning_params']['epochs']
BATCH_SIZE = config['finetuning_params']['batch_size']
GRAD_ACCUM = config['finetuning_params']['grad_accum']
LOGGING_STEPS = config['finetuning_params']['logging_steps']
WEIGHT_DECAY = config['finetuning_params']['weight_decay']
WARMUP_STEPS = config['finetuning_params']['warmup_steps']
GRADIENT_CHECKPOINTING = config['finetuning_params']['gradient_checkpoints']
REPORT_TO = config['finetuning_params']['report_to']
LOGGING_STRATEGY = config['finetuning_params']['logging_strategy']
EVALUATION_STRATEGY = config['finetuning_params']['evaluation_strategy']
SAVE_STRATEGY = config['finetuning_params']['save_strategy']
FP16 = config['finetuning_params']['fp16']
BF16 = config['finetuning_params']['bf16']
TF32 = config['finetuning_params']['tf32']
DATALOADER_NUM_WORKERS = config['finetuning_params']['dataloader_num_workers']
DATALOADER_PIN_MEMORY = config['finetuning_params']['dataloader_pin_memory']
OPTIM = config['finetuning_params']['optim']
LOAD_BEST_MODEL = config['finetuning_params']['load_best_model']
GREATER_IS_BETTER = config['finetuning_params']['greater_is_better']
METRIC_FOR_BEST_MODEL = config['finetuning_params']['metric_for_best_model']
MAX_LENGTH = config['finetuning_params']['max_length']
TRAIN_SPLIT = config['finetuning_params']['train_split']

#----------------------------------------------------------------------------------------------------------------
# SQL VALIDATION PARAMETERS
#----------------------------------------------------------------------------------------------------------------
INPUT_FILE  = f"{PROJECT_ROOT}/{config['sql_validation']['input_file']}"
OUTPUT_FILE = f"{PROJECT_ROOT}/{config['sql_validation']['output_file']}"