import os
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from my_datasets.Tokenizer import Tokenizer, pad_sequence, process_cache


class LoadSingleSentenceClassification:
    def __init__(self, vocab_path=None, tokenizer=None, batch_size=32, max_sen_len=None,
                 split_sep='\t', max_position_embedding=512, is_sample_shuffle=True):
        self.vocab = Tokenizer(vocab_path)
        self.PAD_IDX = self.vocab['[PAD]']
        self.SEP_IDX = self.vocab['[SEP]']
        self.CLS_IDX = self.vocab['[CLS]']
        self.batch_size = batch_size
        self.split_sep = split_sep
        self.max_position_embedding = max_position_embedding
        self.is_sample_shuffle = is_sample_shuffle
        if isinstance(max_sen_len, int) and max_sen_len > max_position_embedding:
            max_sen_len = max_position_embedding
        self.max_sen_len = max_sen_len

    @process_cache(unique_key=['max_sen_len'])
    def data_process(self, file_path=None):
        raw_iter = open(file_path, encoding='utf-8').readlines()
        data = []
        max_len = 0
        for raw in tqdm(raw_iter):
            line = raw.strip('\n').split(self.split_sep)
            sen, label = line[0], int(line[1])
            tmp = [self.CLS_IDX] + [self.vocab[token] for token in sen]
            if len(tmp) > self.max_position_embedding - 1:
                tmp = tmp[:self.max_position_embedding - 1]
            tmp += [self.SEP_IDX]
            tensor_ = torch.tensor(tmp, dtype=torch.long)
            l = torch.tensor(label, dtype=torch.long)
            max_len = max(max_len, tensor_.size(0))
            data.append((tensor_, l))
        return data, max_len

    def generate_batch(self, data_batch):
        batch_sentence, batch_label = [], []
        for sen, label in data_batch:
            batch_sentence.append(sen)
            batch_label.append(label)
        batch_sentence = pad_sequence(batch_sentence, max_len=self.max_sen_len, pad_val=0)
        batch_label = torch.tensor(batch_label)
        return batch_sentence, batch_label

    def load_train_val_test_data(self, train_file_path, test_file_path, val_file_path, test_only=False):
        test_data, _ = self.data_process(file_path=test_file_path)
        test_iter = DataLoader(test_data, batch_size=self.batch_size, shuffle=False,
                               collate_fn=self.generate_batch)
        if test_only:
            return test_iter
        train_data, train_max_len = self.data_process(file_path=train_file_path)
        if self.max_sen_len == 'same':
            self.max_sen_len = train_max_len
        val_data, _ = self.data_process(file_path=val_file_path)
        train_iter = DataLoader(train_data, batch_size=self.batch_size,
                                shuffle=self.is_sample_shuffle, collate_fn=self.generate_batch)
        val_iter = DataLoader(val_data, batch_size=self.batch_size,
                              shuffle=False, collate_fn=self.generate_batch)
        return train_iter, val_iter, test_iter
