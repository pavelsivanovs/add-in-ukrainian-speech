import argparse
import logging

from datasets import load_dataset
from sklearn.metrics import classification_report
import torch
from transformers import Wav2Vec2Processor, Wav2Vec2Config
from tqdm import tqdm

from data import speech_file_to_array, change_path_to_absolute
from model import Wav2Vec2ForDeepfakeDetection
from trainer import get_device


logger = logging.getLogger(__name__)

BASE_MODEL = 'facebook/wav2vec2-base'


def get_preprocess_fn(dataset_path):
    def preprocess(batch):
        absolute_paths = [change_path_to_absolute(dataset_path, path) for path in batch['path']]
        speech_list = [speech_file_to_array(absolute_path) for absolute_path in absolute_paths]
        batch['speech'] = speech_list
        return batch

    return preprocess


def get_predict_fn(model, processor, device):
    def predict(batch):
        features = processor(
            batch['speech'],
            sampling_rate=processor.feature_extractor.sampling_rate,
            return_tensors='pt',
            padding=True
        )
        input_values = features.input_values.to(device)

        with torch.no_grad():
            logits = model(input_values).logits

        pred_ids = torch.argmax(logits, dim=-1).detach().cpu().numpy()
        batch['predicted'] = pred_ids
        batch['logits'] = logits.detach().cpu().numpy()
        return batch

    return predict


def main(args):
    logger.info(f'Initializing evaluation of model {args.model} with data from {args.test_dataset}')

    test_dataset = load_dataset('csv', data_files=args.test_dataset, delimiter='\t')['train']
    logger.info(f'Loaded dataset of size {test_dataset.num_rows}')
    # FOR DEBUGGING
    if args.small:
        test_dataset = test_dataset.select(range(32))

    device = get_device()
    config = Wav2Vec2Config.from_pretrained(args.model)
    processor = Wav2Vec2Processor.from_pretrained(BASE_MODEL)
    model = Wav2Vec2ForDeepfakeDetection.from_pretrained(args.model).to(device)

    preprocess = get_preprocess_fn(args.test_dataset)
    predict = get_predict_fn(model, processor, device)
    logger.info('Preprocessing data.')
    test_dataset = test_dataset.map(preprocess, batched=True, batch_size=8, num_proc=8)
    results = test_dataset.map(predict, batched=True, batch_size=4)

    label_names = [str(config.id2label[i]) for i in range(config.num_labels)]
    y_true = [config.label2id[name] for name in results['label']]
    y_pred = results['predicted']

    # report = classification_report(y_true, y_pred, labels=, target_names=label_names, digits=4)
    report = classification_report(y_true, y_pred, digits=4)
    print(report)


if __name__ == '__main__':
    logging.basicConfig(level=logging.DEBUG, format='%(asctime)s:%(levelname)s:%(name)s:%(message)s')

    parser = argparse.ArgumentParser(prog='Evaluate model')
    parser.add_argument('model', help='Model name or path')
    parser.add_argument('test_dataset', help='Path to the test dataset TSV file')
    parser.add_argument('--n', default=3)
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    main(args)