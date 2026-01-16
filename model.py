from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2PreTrainedModel,
    Wav2Vec2Model
)
from transformers.file_utils import ModelOutput


@dataclass
class SpeechClassifierOutput(ModelOutput):
    loss: torch.FloatTensor | None = None
    logits: torch.FloatTensor = None
    hidden_states: tuple[torch.FloatTensor] | None = None
    attentions: tuple[torch.FloatTensor] | None = None


class Wav2VecClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.final_dropout)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

    def forward(self, features, **kwargs):
        x = features
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x


class Wav2Vec2ForDeepfakeDetection(Wav2Vec2PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.pooling_mode = config.pooling_mode
        self.config = config

        self.wav2vec2 = Wav2Vec2Model(config)
        self.classifier = Wav2VecClassificationHead(config)

        mce = nn.MSELoss()
        cross_entropy = nn.CrossEntropyLoss()
        bce = nn.BCEWithLogitsLoss()
        self.loss_map = {
            'regression': lambda logits, labels: mce(logits.view(-1, self.num_labels), labels),
            'single_label_classification': lambda logits, labels: cross_entropy(logits.view(-1, self.num_labels), labels),
            'multi_label_classification': lambda logits, labels: bce(logits, labels)
        }
        self.merge_fn_map = {
            'mean': lambda x: torch.mean(x, dim=1),
            'sum': lambda x: torch.sum(x, dim=1),
            'max': lambda x: torch.max(x, dim=1)[0],
        }

        self.init_weights()

    def freeze_feature_extractor(self):
        self.wav2vec2.feature_extractor._freeze_parameters()

    def merge(self, hidden_states, mode='mean'):
        if mode not in self.merge_fn_map.keys():
            raise Exception('Bad merging mode!!!')
        return self.merge_fn_map[mode](hidden_states)

    def forward(self, input_values, attention_mask=None, output_attentions=None, output_hidden_states=None, return_dict=None,
                labels=None):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.wav2vec2(
            input_values,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = outputs[0]
        hidden_states = self.merge(hidden_states, self.pooling_mode)
        logits = self.classifier(hidden_states)

        loss = None
        if labels is not None:
            if self.config.problem_type is None:
                if self.num_labels == 1:
                    self.config.problem_type = 'regression'
                elif self.num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
                    self.config.problem_type = 'single_label_classification'
                else:
                    self.config.problem_type = 'multi_label_classification'

            loss_fn = self.loss_map[self.config.problem_type]
            loss = loss_fn(logits, labels)

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SpeechClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=hidden_states,
            attentions=outputs.attentions,
        )