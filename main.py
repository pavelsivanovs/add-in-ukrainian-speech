import argparse
import logging
import os

import numpy as np
from transformers import (
    AutoConfig,
    EarlyStoppingCallback,
    EvalPrediction,
    TrainingArguments,
    Wav2Vec2Processor
)

from collator import DataCollator
from model import Wav2Vec2ForDeepfakeDetection
from data import get_data
from trainer import CTCTrainer

logger = logging.getLogger(__name__)

MODEL_NAME_OR_PATH = 'facebook/wav2vec2-base'
POOLING_MODE = 'mean'  # can also be sum or max

INPUT_COLUMN = 'path'
OUTPUT_COLUMN = 'label'


def compute_metrics(p: EvalPrediction):
    preds = p.predictions[0] if isinstance(p.predictions, tuple) else p.predictions
    preds = np.argmax(preds, axis=1)
    return {'accuracy': (preds == p.label_ids).astype(np.float32).mean().item()}


def main(model_output_path, train_dataset_path, seed, test):
    logger.info(f'Loading model {MODEL_NAME_OR_PATH}')
    processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME_OR_PATH)
    target_sampling_rate = processor.feature_extractor.sampling_rate
    logger.info(f'The target sampling rate: {target_sampling_rate}. Should be 16000')

    data = get_data(
        dataset_path=train_dataset_path,
        input_column=INPUT_COLUMN,
        output_column=OUTPUT_COLUMN,
        target_sampling_rate=target_sampling_rate,
        processor=processor,
        seed=seed
    )
    train_dataset = data['train_ds']
    eval_dataset = data['test_ds']
    num_labels = data['num_labels']
    label2id = data['label2id']
    id2label = data['id2label']

    config = AutoConfig.from_pretrained(
        MODEL_NAME_OR_PATH,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        final_dropout=0.2,
        finetuning_task='wav2vec2_clf'
    )
    setattr(config, 'pooling_mode', POOLING_MODE)

    model = Wav2Vec2ForDeepfakeDetection.from_pretrained(
        MODEL_NAME_OR_PATH,
        config=config,
    )

    data_collator = DataCollator(processor=processor, padding=True)

    training_args = TrainingArguments(
        output_dir=model_output_path,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        eval_strategy='steps',
        num_train_epochs=1,
        save_steps=50,
        eval_steps=50,
        logging_steps=10,
        learning_rate=1e-4,
        seed=seed,
        save_total_limit=3,
        report_to='none',
        load_best_model_at_end=True,
        metric_for_best_model='accuracy',
    )

    trainer = CTCTrainer(
        model=model,
        data_collator=data_collator,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=processor.feature_extractor,
        callbacks=[EarlyStoppingCallback(early_stopping_threshold=0.01)],
    )

    trainer.train()


if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s:%(levelname)s:%(name)s:%(message)s')

    parser = argparse.ArgumentParser(prog='Train an ADD model.')
    parser.add_argument('model_output_path')
    parser.add_argument('train_dataset_path')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()

    main(args.model_output_path, args.train_dataset_path, args.seed, args.test)
