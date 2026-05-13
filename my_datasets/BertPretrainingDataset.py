import os
import random
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from my_datasets.Tokenizer import Tokenizer, pad_sequence, process_cache


def read_songci(filepath=None, seps='。'):
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    paragraphs = []
    for line in tqdm(lines, ncols=80, desc=" ## 正在读取原始数据"):
        if "□" in line or "……" in line or len(line.split('。')) < 2:
            continue
        paragraphs.append([line[0]])
        line = line.strip()
        for w in line[1:]:
            if paragraphs[-1][-1][-1] in seps:
                paragraphs[-1].append(w)
            else:
                paragraphs[-1][-1] += w
    random.shuffle(paragraphs)
    return paragraphs


class LoadBertPretrainingDataset:
    def __init__(self, vocab_path=None, tokenizer=None, batch_size=32, max_sen_len=None,
                 data_name=None, max_position_embedding=512, is_sample_shuffle=True,
                 masked_rate=0.15, masked_token_rate=0.8, masked_token_unchanged_rate=0.5,
                 sep="。", random_state=2020):
        self.vocab = Tokenizer(vocab_path)
        self.PAD_IDX = self.vocab['[PAD]']
        self.SEP_IDX = self.vocab['[SEP]']
        self.MASK_IDX = self.vocab['[MASK]']
        self.CLS_IDX = self.vocab['[CLS]']
        self.batch_size = batch_size
        self.sep = sep
        self.max_position_embedding = max_position_embedding
        self.is_sample_shuffle = is_sample_shuffle
        if isinstance(max_sen_len, int) and max_sen_len > max_position_embedding:
            max_sen_len = max_position_embedding
        self.max_sen_len = max_sen_len
        self.masked_rate = masked_rate
        self.masked_token_rate = masked_token_rate
        self.masked_token_unchanged_rate = masked_token_unchanged_rate
        self.random_state = random_state
        self.data_name = data_name
        self.tokenizer = tokenizer
        random.seed(random_state)

    def get_format_data(self, file_path):
        if self.data_name == 'songci':
            return read_songci(filepath=file_path, seps=self.sep)
        else:
            raise ValueError(f"data_name不存在")

    @staticmethod
    def get_next_sentence_sample(sentence, next_sentence, paragraphs):
        if random.random() < 0.5:
            is_next = True
        else:
            new_next_sentence = next_sentence
            while next_sentence == new_next_sentence:
                new_next_sentence = random.choice(random.choice(paragraphs))
            next_sentence = new_next_sentence
            is_next = False
        return sentence, next_sentence, is_next

    def replace_masked_tokens(self, token_ids, candidate_pred_positions, num_mlm_preds):
        pred_positions = []
        mlm_input_tokens_id = [token_id for token_id in token_ids]
        for mlm_pred_position in candidate_pred_positions:
            if len(pred_positions) >= num_mlm_preds:
                break
            masked_token_id = None
            if random.random() < self.masked_token_rate:
                masked_token_id = self.MASK_IDX
            else:
                if random.random() < self.masked_token_unchanged_rate:
                    masked_token_id = token_ids[mlm_pred_position]
                else:
                    masked_token_id = random.randint(0, len(self.vocab) - 1)
            mlm_input_tokens_id[mlm_pred_position] = masked_token_id
            pred_positions.append(mlm_pred_position)
        mlm_label = [self.PAD_IDX if idx not in pred_positions else token_ids[idx]
                     for idx in range(len(token_ids))]
        return mlm_input_tokens_id, mlm_label

    def get_masked_sample(self, token_ids):
        candidate_pred_positions = []
        for i, ids in enumerate(token_ids):
            if ids in [self.CLS_IDX, self.SEP_IDX]:
                continue
            candidate_pred_positions.append(i)
        random.shuffle(candidate_pred_positions)
        num_mlm_preds = max(1, round(self.masked_rate * len(token_ids)))
        mlm_input_tokens_id, mlm_label = self.replace_masked_tokens(
            token_ids, candidate_pred_positions, num_mlm_preds)
        return mlm_input_tokens_id, mlm_label

    @process_cache(unique_key=['max_sen_len', 'random_state', 'masked_rate',
                                'masked_token_rate', 'masked_token_unchanged_rate'])
    def data_process(self, file_path=None):
        paragraphs = self.get_format_data(file_path)
        data = []
        max_len = 0
        for paragraph in tqdm(paragraphs):
            for i in range(len(paragraph) - 1):
                sentence, next_sentence, is_next = self.get_next_sentence_sample(
                    paragraph[i], paragraph[i + 1], paragraphs)
                token_a_ids = [self.vocab[token] for token in self.tokenizer(sentence)]
                token_b_ids = [self.vocab[token] for token in self.tokenizer(next_sentence)]
                token_ids = [self.CLS_IDX] + token_a_ids + [self.SEP_IDX] + token_b_ids
                seg1 = [0] * (len(token_a_ids) + 2)
                seg2 = [0] * (len(token_b_ids) + 1)
                segs = seg1 + seg2
                if len(token_ids) > self.max_position_embedding - 1:
                    token_ids = token_ids[:self.max_position_embedding - 1]
                    segs = segs[:self.max_position_embedding]
                token_ids += [self.SEP_IDX]
                segs = torch.tensor(segs, dtype=torch.long)
                nsp_label = torch.tensor(int(is_next), dtype=torch.long)
                mlm_input_tokens_id, mlm_label = self.get_masked_sample(token_ids)
                token_ids = torch.tensor(mlm_input_tokens_id, dtype=torch.long)
                mlm_label = torch.tensor(mlm_label, dtype=torch.long)
                max_len = max(max_len, token_ids.size(0))
                data.append([token_ids, segs, nsp_label, mlm_label])
        all_data = {'data': data, 'max_len': max_len}
        return all_data

    def generate_batch(self, data_batch):
        b_token_ids, b_segs, b_nsp_label, b_mlm_label = [], [], [], []
        for token_ids, segs, nsp_label, mlm_label in data_batch:
            b_token_ids.append(token_ids)
            b_segs.append(segs)
            b_nsp_label.append(nsp_label)
            b_mlm_label.append(mlm_label)
        b_token_ids = pad_sequence(b_token_ids, max_len=self.max_sen_len, pad_val=0)
        b_segs = pad_sequence(b_segs, max_len=self.max_sen_len, pad_val=0)
        b_nsp_label = torch.tensor(b_nsp_label, dtype=torch.long)
        b_mlm_label = pad_sequence(b_mlm_label, max_len=self.max_sen_len, pad_val=0)
        padding_mask = (b_token_ids != self.PAD_IDX) * 1
        return b_token_ids, b_segs, b_nsp_label, b_mlm_label, padding_mask

    def load_train_val_test_data(self, train_file_path, test_file_path, val_file_path, test_only=False):
        test_data = self.data_process(file_path=test_file_path)['data']
        test_iter = DataLoader(test_data, batch_size=self.batch_size, shuffle=False,
                               collate_fn=self.generate_batch)
        if test_only:
            return test_iter
        train_data_dict = self.data_process(file_path=train_file_path)
        train_data = train_data_dict['data']
        train_max_len = train_data_dict['max_len']
        if self.max_sen_len == 'same':
            self.max_sen_len = train_max_len
        val_data = self.data_process(file_path=val_file_path)['data']
        train_iter = DataLoader(train_data, batch_size=self.batch_size,
                                shuffle=self.is_sample_shuffle, collate_fn=self.generate_batch)
        val_iter = DataLoader(val_data, batch_size=self.batch_size,
                              shuffle=False, collate_fn=self.generate_batch)
        return train_iter, val_iter, test_iter
