import os
import time
import logging
import torch
import sys
sys.path.insert(0, '.')
from my_utils.config_helper import BertConfig
from log_helper import logger_init
from Bert.BertClassification import BertForSentenceClassification
from my_datasets.SingleSentenceClassification import LoadSingleSentenceClassification
from eval.SentenceClassificationEval import evaluate


class ModelConfig:
    def __init__(self):
        self.project_dir = './/'
        self.dataset_dir = self.project_dir + 'data//'
        self.config_dir = self.project_dir + 'dict//'
        self.pretrained_model_path = self.project_dir + 'model//pytorch_model.bin'
        self.vocab_path = self.project_dir + 'model//vocab.txt'
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.train_file_path = self.dataset_dir + 'toutiao_train.txt'
        self.val_file_path = self.dataset_dir + 'toutiao_val.txt'
        self.test_file_path = self.dataset_dir + 'toutiao_test.txt'
        self.model_save_dir = self.project_dir + 'cache//'
        self.logs_save_dir = self.project_dir + 'logs//'
        self.split_sep = '_!_'
        self.is_sample_shuffle = True
        self.batch_size = 64
        self.max_sen_len = 'same'
        self.num_labels = 15
        self.epochs = 10
        self.pad_token_id = 0
        self.model_val_per_epoch = 2
        logger_init(log_file_name='single.log', log_level=logging.INFO,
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
    model = BertForSentenceClassification(config, config.pretrained_model_path)
    model_save_path = os.path.join(config.model_save_dir, 'model.pt')
    if os.path.exists(model_save_path):
        loaded_paras = torch.load(model_save_path, weights_only=True)
        model.load_state_dict(loaded_paras)
        logging.info("## 成功载入已有模型，进行追加训练......")
    model = model.to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-5)
    model.train()

    data_loader = LoadSingleSentenceClassification(
        vocab_path=config.vocab_path, tokenizer=None,
        batch_size=config.batch_size, max_sen_len=config.max_sen_len,
        split_sep=config.split_sep,
        max_position_embedding=config.max_position_embedding,
        is_sample_shuffle=config.is_sample_shuffle)
    train_iter, test_iter, val_iter = data_loader.load_train_val_test_data(
        config.train_file_path, config.val_file_path, config.test_file_path)

    max_acc = 0
    for epoch in range(config.epochs):
        losses = 0
        start_time = time.time()
        for idx, (sample, label) in enumerate(train_iter):
            sample = sample.to(config.device)
            label = label.to(config.device)
            padding_mask = (sample != data_loader.PAD_IDX) * 1
            loss, logits = model(
                input_ids=sample, padding_mask=padding_mask,
                position_ids=None, labels=label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses += loss.item()
            acc = (logits.argmax(1) == label).float().mean()
            if idx % 10 == 0:
                logging.info(f"Epoch: {epoch}, Batch[{idx}/{len(train_iter)}], "
                             f"Train loss :{loss.item():.3f}, Train acc: {acc:.3f}")
        end_time = time.time()
        train_loss = losses / len(train_iter)
        logging.info(f"Epoch: {epoch}, Train loss: {train_loss:.3f}, Epoch time = {(end_time - start_time):.3f}s")
        if (epoch + 1) % config.model_val_per_epoch == 0:
            acc = evaluate(val_iter, model, config.device, data_loader.PAD_IDX)
            logging.info(f"Accuracy on val {acc:.3f}")
            if acc > max_acc:
                max_acc = acc
                torch.save(model.state_dict(), model_save_path)


if __name__ == '__main__':
    train()
