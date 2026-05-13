import os
import time
import logging
from copy import deepcopy
import torch
import sys
sys.path.insert(0, '.')
from my_utils.config_helper import BertConfig
from log_helper import logger_init
from Bert.BertModelTrain import BertForPretrainingModel
from my_datasets.BertPretrainingDataset import LoadBertPretrainingDataset
from eval.PretrainedEval import accuracy, evaluate
from transformers import get_polynomial_decay_schedule_with_warmup


class ModelConfig:
    def __init__(self):
        self.project_dir = './/'
        self.dataset_dir = self.project_dir + 'data//SongCi//'
        self.config_dir = self.project_dir + 'dict//'
        self.pretrained_model_path = self.project_dir + 'model//pytorch_model.bin'
        self.vocab_path = self.project_dir + 'model//vocab.txt'
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.train_file_path = self.dataset_dir + 'songci.train.txt'
        self.val_file_path = self.dataset_dir + 'songci.valid.txt'
        self.test_file_path = self.dataset_dir + 'songci.test.txt'
        self.model_save_dir = self.project_dir + 'cache//'
        self.logs_save_dir = self.project_dir + 'logs//'
        self.data_name = 'songci'
        self.masked_rate = 0.15
        self.use_embedding_weight = True
        self.masked_token_rate = 0.8
        self.masked_token_unchanged_rate = 0.5
        self.sep = "。"
        self.learning_rate = 4e-5
        self.is_sample_shuffle = True
        self.batch_size = 64
        self.max_sen_len = 'same'
        self.num_labels = 15
        self.epochs = 10
        self.pad_token_id = 0
        self.model_val_per_epoch = 2
        self.weight_decay = 0.1
        self.random_state = 2022
        self.power = 1
        logger_init(log_file_name='pretrain.log', log_level=logging.INFO,
                    log_dir=self.logs_save_dir)
        if not os.path.exists(self.model_save_dir):
            os.makedirs(self.model_save_dir)

        bert_config_path = self.config_dir + 'bert.ini'
        bert_config = BertConfig(bert_config_path)
        for key, value in bert_config.__dict__.items():
            self.__dict__[key] = value
        logging.info(" ### 将当前配置打印到日志文件中 ")
        for key, value in self.__dict__.items():
            logging.info(f"###  {key} = {value}")


def train():
    config = ModelConfig()
    model = BertForPretrainingModel(config, config.pretrained_model_path)
    model_save_path = os.path.join(config.model_save_dir, 'pretrained_model.pt')
    last_epoch = -1
    if os.path.exists(model_save_path):
        checkpoint = torch.load(model_save_path)
        last_epoch = checkpoint['last_epoch']
        loaded_paras = checkpoint['model_state_dict']
        model.load_state_dict(loaded_paras)
        logging.info("## 成功载入已有模型，进行追加训练......")
    model = model.to(config.device)

    model.train()
    from transformers import BertTokenizer
    bert_tokenize = BertTokenizer.from_pretrained('./model//').tokenize

    data_loader = LoadBertPretrainingDataset(
        vocab_path=config.vocab_path, tokenizer=bert_tokenize,
        batch_size=config.batch_size, max_sen_len=config.max_sen_len,
        data_name=config.data_name, masked_rate=config.masked_rate,
        masked_token_rate=config.masked_token_rate,
        masked_token_unchanged_rate=config.masked_token_unchanged_rate,
        sep=config.sep,
        max_position_embedding=config.max_position_embedding,
        is_sample_shuffle=config.is_sample_shuffle)
    train_iter, test_iter, val_iter = data_loader.load_train_val_test_data(
        config.train_file_path, config.val_file_path, config.test_file_path)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": config.weight_decay,
            "initial_lr": config.learning_rate
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
            "initial_lr": config.learning_rate
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
    scheduler = get_polynomial_decay_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(len(train_iter) * 0),
        num_training_steps=int(config.epochs * len(train_iter)),
        power=config.power,
        last_epoch=last_epoch)

    max_acc = 0
    state_dict = None
    for epoch in range(config.epochs):
        total_losses = 0
        start_time = time.time()
        for idx, (b_token_ids, b_segs, b_nsp_label, b_mlm_label, padding_mask) in enumerate(train_iter):
            b_token_ids = b_token_ids.to(config.device)
            b_segs = b_segs.to(config.device)
            b_nsp_label = b_nsp_label.to(config.device)
            b_mlm_label = b_mlm_label.to(config.device)
            padding_mask = padding_mask.to(config.device)

            total_loss, mlm_loss, nsp_loss, mlm_prediction, nsp_prediction_logits = model(
                input_ids=b_token_ids, padding_mask=padding_mask,
                token_type_ids=b_segs, position_ids=None,
                next_sentence_labels=b_nsp_label, masked_lm_labels=b_mlm_label)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            scheduler.step()
            total_losses += total_loss.item()
            mlm_acc, _, _, nsp_acc, _, _ = accuracy(
                mlm_prediction, nsp_prediction_logits, b_mlm_label,
                b_nsp_label, data_loader.PAD_IDX)
            if idx % 10 == 0:
                logging.info(f"Epoch: {epoch}, Batch[{idx}/{len(train_iter)}], "
                             f"Train loss :{total_loss.item():.3f}, "
                             f"Train mlm_acc : {mlm_acc:.3f},Train nsp_acc : {nsp_acc:.3f}")
        end_time = time.time()
        train_loss = total_losses / len(train_iter)
        logging.info(f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Epoch time = {(end_time - start_time):.3f}s")
        if (epoch + 1) % config.model_val_per_epoch == 0:
            mlm_acc, nsp_acc = evaluate(config, val_iter, model, data_loader.PAD_IDX)
            logging.info(f"Val mlm_acc : {mlm_acc:.3f},Val nsp_acc :{nsp_acc:.3f}")
            if mlm_acc > max_acc:
                max_acc = mlm_acc
                state_dict = deepcopy(model.state_dict())
                torch.save({'model_state_dict': state_dict, 'last_epoch': scheduler.last_epoch},
                           model_save_path)


if __name__ == '__main__':
    train()
