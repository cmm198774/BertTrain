import os
import time
import logging
import torch
from functools import wraps


class Tokenizer(object):
    def __init__(self, vocab_path):
        self.word2idx = {}
        self.idx2word = {}
        with open(vocab_path, 'r', encoding='utf-8') as f:
            for i, word in enumerate(f):
                w = word.strip('\n')
                self.word2idx[w] = i
                self.idx2word[i] = w

    def __getitem__(self, token):
        return self.word2idx.get(token, self.word2idx.get('[UNK]'))

    def __len__(self):
        return len(self.word2idx)


def pad_sequence(sequence, max_len=None, pad_val=0):
    if max_len is None:
        max_len = max([s.size(0) for s in sequence])
    out_tensors = []
    for tensor in sequence:
        if tensor.size(0) < max_len:
            tensor = torch.cat([tensor, torch.tensor([pad_val] * (max_len - tensor.size(0)))], dim=0)
        else:
            tensor = tensor[:max_len]
        out_tensors.append(tensor)
    out_tensors = torch.stack(out_tensors, dim=0)
    return out_tensors


def process_cache(unique_key=None):
    if unique_key is None:
        raise ValueError("unique key 不能为空，指定相关成员变量，比如[top_k,max_seq_len]")

    def decoration_function(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            logging.info(f" ## 索引预处理缓存文件的参数为：{unique_key}")
            obj = args[0]
            file_path = kwargs['file_path']
            file_path = file_path.replace('\\', '/').replace('//', '/')
            file_dir = f"{os.sep}".join(file_path.split('/')[:-1])
            file_name = "".join(file_path.split('/')[-1].split('.')[:-1])
            paras = f"cache_{file_name}_"
            for k in unique_key:
                paras += f"{k}{obj.__dict__[k]}_"
            cache_path = os.path.join(file_dir, paras[:-1] + '.pt')
            start_time = time.time()
            if not os.path.exists(cache_path):
                logging.info(f"缓存文件 {cache_path} 不存在，重新处理并缓存！")
                data = func(*args, **kwargs)
                with open(cache_path, 'wb') as f:
                    torch.save(data, f)
            else:
                logging.info(f"缓存文件 {cache_path} 存在，直接载入缓存文件！")
                with open(cache_path, 'rb') as f:
                    data = torch.load(f)
            end_time = time.time()
            logging.info(f"数据预处理一共耗时{(end_time - start_time):.3f}s")
            return data
        return wrapper
    return decoration_function
