import csv
import os
import random
import time
from contextlib import contextmanager
from itertools import product

import numpy as np
import pandas as pd
import h5py
import torch
import json

from Bio import SeqIO
from termcolor import cprint
from torch.utils.data import Dataset
from torch.optim.lr_scheduler import _LRScheduler

from torch.optim.lr_scheduler import ReduceLROnPlateau
from transformers import BertTokenizer, BertModel

from utils.gen_bert_embedding import circRNABert



def seq2kmer(seq, k):
    """
    Convert original sequence to kmers

    Arguments:
    seq -- str, original sequence.
    k -- int, kmer of length k specified.

    Returns:
    kmers -- str, kmers separated by space

    """
    seq_length = len(seq)
    sub_seq = 'ATCG'
    import random
    rand1 = random.randint(0, 3)  # [0,3]
    rand2 = random.randint(0, 3)
    # seq = sub_seq[rand1] + seq + sub_seq[rand2]
    kmer = [seq[x:x + k] for x in range(seq_length - k + 1)]
    return kmer


def split_dataset(data1, data2, targets, valid_frac=0.2):
    ind0 = np.where(targets < 0.5)[0]
    ind1 = np.where(targets >= 0.5)[0]

    n_neg = int(len(ind0) * valid_frac)
    n_pos = int(len(ind1) * valid_frac)

    shuf_neg = np.random.permutation(len(ind0))
    shuf_pos = np.random.permutation(len(ind1))

    X_train1 = np.concatenate((data1[ind1[shuf_pos[n_pos:]]], data1[ind0[shuf_neg[n_neg:]]]))
    X_train2 = np.concatenate((data2[ind1[shuf_pos[n_pos:]]], data2[ind0[shuf_neg[n_neg:]]]))
    Y_train = np.concatenate((targets[ind1[shuf_pos[n_pos:]]], targets[ind0[shuf_neg[n_neg:]]]))
    train = [X_train1, X_train2, Y_train]

    X_test1 = np.concatenate((data1[ind1[shuf_pos[:n_pos]]], data1[ind0[shuf_neg[:n_neg]]]))
    X_test2 = np.concatenate((data2[ind1[shuf_pos[:n_pos]]], data2[ind0[shuf_neg[:n_neg]]]))
    Y_test = np.concatenate((targets[ind1[shuf_pos[:n_pos]]], targets[ind0[shuf_neg[:n_neg]]]))
    test = [X_test1, X_test2, Y_test]

    return train, test



def param_num(model):
    num_param0 = sum(p.numel() for p in model.parameters())
    num_param1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("===========================")
    print("Total params:", num_param0)
    print("Trainable params:", num_param1)
    print("Non-trainable params:", num_param0 - num_param1)
    print("===========================")


class myDataset(Dataset):
    def __init__(self, bert_embedding, structure, label):
        self.embedding = bert_embedding
        self.structs = structure
        self.label = label

    def __getitem__(self, index):
        embedding = self.embedding[index]
        struct = self.structs[index]
        label = self.label[index]

        return embedding, struct, label

    def __len__(self):
        return len(self.label)


def read_csv(path):
    # load sequences
    df = pd.read_csv(path, sep='\t', header=None)
    df = df.loc[df[0] != "Type"]

    Type = 0
    loc = 1
    Seq = 2
    Str = 3
    Score = 4
    label = 5

    # rnac_set = df[Type].to_numpy()
    # loc = df[loc].to_numpy()
    sequences = df[Seq].to_numpy()
    structs = df[Str].to_numpy()
    targets = df[label].to_numpy().astype(np.float32).reshape(-1, 1)
    return sequences, structs, targets


def read_csv_with_name(path):
    # load sequences
    df = pd.read_csv(path, sep='\t', header=None)
    df = df.loc[df[0] != "Type"]

    Type = 0
    loc = 1
    Seq = 2
    Str = 3
    Score = 4
    label = 5

    names = df[loc]
    names = (names.str.split("|", expand=False).str[:3].str.join("_")).to_numpy()
    sequences = df[Seq].to_numpy()
    structs = df[Str].to_numpy()
    targets = df[label].to_numpy().astype(np.float32).reshape(-1, 1)
    return names, sequences, structs, targets


def read_h5(file_path):
    f = h5py.File(file_path)
    embedding = np.array(f['bert_embedding']).astype(np.float32)
    structure = np.array(f['structure']).astype(np.float32)
    label = np.array(f['label']).astype(np.int32)
    f.close()
    return embedding, structure, label

def convert_one_hot(sequence, max_length=None):
    """convert DNA/RNA sequences to a one-hot representation"""
    one_hot_seq = []
    for seq in sequence:
        seq = seq.upper()
        seq_length = len(seq)
        one_hot = np.zeros((4,seq_length))
        index = [j for j in range(seq_length) if seq[j] == 'A']
        # print(index)
        one_hot[0,index] = 1
        index = [j for j in range(seq_length) if seq[j] == 'C']
        one_hot[1,index] = 1
        index = [j for j in range(seq_length) if seq[j] == 'G']
        one_hot[2,index] = 1
        index = [j for j in range(seq_length) if (seq[j] == 'U') | (seq[j] == 'T')]
        one_hot[3,index] = 1

        # handle boundary conditions with zero-padding
        if max_length:
            offset1 = int((max_length - seq_length)/2)
            offset2 = max_length - seq_length - offset1

            if offset1:
                one_hot = np.hstack([np.zeros((4,offset1)), one_hot])
            if offset2:
                one_hot = np.hstack([one_hot, np.zeros((4,offset2))])

        one_hot_seq.append(one_hot)

    # convert to numpy array
    one_hot_seq = np.array(one_hot_seq)

    return one_hot_seq


def convert_one_hot2(sequence, attention, max_length=None):
    """convert DNA/RNA sequences to a one-hot representation"""
    one_hot_seq = []
    for seq in sequence:
        seq = seq.upper()
        seq_length = len(seq)
        one_hot = np.zeros((4,seq_length))
        index = [j for j in range(seq_length) if seq[j] == 'A']
        for i in index:
            one_hot[0,i] = attention[i]
        index = [j for j in range(seq_length) if seq[j] == 'C']
        for i in index:
            one_hot[1,i] = attention[i]
        index = [j for j in range(seq_length) if seq[j] == 'G']
        for i in index:
            one_hot[2,i] = attention[i]
        index = [j for j in range(seq_length) if (seq[j] == 'U') | (seq[j] == 'T')]
        for i in index:
            one_hot[3,i] = attention[i]

        # handle boundary conditions with zero-padding
        if max_length:
            offset1 = int((max_length - seq_length)/2)
            offset2 = max_length - seq_length - offset1

            if offset1:
                one_hot = np.hstack([np.zeros((4,offset1)), one_hot])
            if offset2:
                one_hot = np.hstack([one_hot, np.zeros((4,offset2))])

        one_hot_seq.append(one_hot)

    # convert to numpy array
    one_hot_seq = np.array(one_hot_seq)

    return one_hot_seq

class GradualWarmupScheduler(_LRScheduler):
    """ Gradually warm-up(increasing) learning rate in optimizer.
    Proposed in 'Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour'.
    Args:
        optimizer (Optimizer): Wrapped optimizer.
        multiplier: target learning rate = base lr * multiplier
        total_epoch: target learning rate is reached at total_epoch, gradually
        after_scheduler: after target_epoch, use this scheduler(eg. ReduceLROnPlateau)
    """

    def __init__(self, optimizer, multiplier, total_epoch, after_scheduler=None):
        self.multiplier = multiplier
        if self.multiplier <= 1.:
            raise ValueError('multiplier should be greater than 1.')
        self.total_epoch = total_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.after_scheduler.base_lrs = [base_lr * self.multiplier for base_lr in self.base_lrs]
                    self.finished = True
                return self.after_scheduler.get_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]

        return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in
                self.base_lrs]

    def step_ReduceLROnPlateau(self, metrics, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch if epoch != 0 else 1  # ReduceLROnPlateau is called at the end of epoch, whereas others are called at beginning
        if self.last_epoch <= self.total_epoch:
            warmup_lr = [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in
                         self.base_lrs]
            for param_group, lr in zip(self.optimizer.param_groups, warmup_lr):
                param_group['lr'] = lr
        else:
            if epoch is None:
                self.after_scheduler.step(metrics, None)
            else:
                self.after_scheduler.step(metrics, epoch - self.total_epoch)

    def step(self, epoch=None, metrics=None):
        if type(self.after_scheduler) != ReduceLROnPlateau:
            if self.finished and self.after_scheduler:
                if epoch is None:
                    self.after_scheduler.step(None)
                else:
                    self.after_scheduler.step(epoch - self.total_epoch)
            else:
                return super(GradualWarmupScheduler, self).step(epoch)
        else:
            self.step_ReduceLROnPlateau(metrics, epoch)



def save_result(best_acc, best_auc, file_name, results_file):
    best = 0
    a = 0
    # 检查文件是否存在，如果不存在就创建
    if not os.path.exists(results_file):
        with open(results_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['file_name', 'auc', 'acc'])
    # 用于标记是否找到匹配行的变量
    found_match = False
    # 读取CSV文件并检查是否存在匹配行
    with open(results_file, mode='r', newline='') as file:
        reader = csv.reader(file)
        rows = list(reader)
        for row in rows:
            if row[0] == file_name:
                # 找到匹配的行，更新best_auc和best_acc
                best = float(row[1])
                a = 0.7 * float(row[1]) + 0.3 * float(row[2])
                row[1] = str(best_auc)
                row[2] = str(best_acc)
                found_match = True
                break
    # 如果未找到匹配行，则追加新的数据
    if not found_match:
        with open(results_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([file_name, best_auc, best_acc])
            print("New data appended to", results_file)
            return True
    else:
        b = 0.7 * best_auc + 0.3 * best_acc
        # 如果找到匹配行且是当前最优的，则写回更新后的数据
        # if best < best_auc:
        if a < b:
            with open(results_file, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerows(rows)
                print("Data updated in", results_file)
                return True
        else:
            print("not the best auc:", best_auc)
            return False

def save_roc_curves(best_roc_curves, results_path, file_name, data_dropout, item):
    save_path = results_path + "/roc_drop" + data_dropout + item
    os.makedirs(save_path, exist_ok=True)
    save_path = save_path + "/" + file_name + "_roc_curves.csv"
    with open(save_path, mode='w', newline='') as file:
        writer = csv.writer(file)
        # 写入表头
        writer.writerow(['fpr', 'tpr'])
        # 写入数据
        writer.writerows(zip(best_roc_curves[0], best_roc_curves[1]))
        print(f'数据已成功保存到 {save_path}')

def save_middel_result(auc_list, acc_list, epoch_list, middel_result_file):
    with open(middel_result_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['auc', 'acc', 'epoch'])  # 写入表头
        for i, (auc, acc, epoch) in enumerate(zip(auc_list, acc_list, epoch_list)):
            writer.writerow([auc, acc, epoch])


def log_print(text, color=None, on_color=None, attrs=None):
    if cprint is not None:
        cprint(text, color=color, on_color=on_color, attrs=attrs)
    else:
        print(text)



def getLabel(args, z_curve, label):
    if args.z_curve:
        label = z_curve['label']
    return label



def fix_seed(seed):
    """
    Seed all necessary random number generators.
    """
    if seed is None:
        seed = random.randint(1, 10000)
        print("seed:", seed)
    torch.set_num_threads(1)  # Suggested for issues with deadlocks, etc.
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = True
    # torch.backends.cudnn.enabled = True
    # print("[Info] cudnn.deterministic set to True. CUDNN-optimized code may be slow.")

def load_dict_from_json(json_file_path):
    """
    从JSON文件中加载词典
    """
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data_dict = json.load(f)
    return data_dict


# 在全局或类级别缓存数据
_cached_data = None
"""
    根据源序列查询同源序列
"""
def searchHomologousSeqFeature(args, sequence):
    global _cached_data
    if _cached_data is None:
        # 初始化空字典来存储合并后的数据
        _cached_data = {}

        # 定义正负样本 JSON 文件路径
        positive_json_path = os.path.join(args.data_path, 'homologousSeq/', args.data_file + '_embeddings_postive.json')
        negative_json_path = os.path.join(args.data_path, 'homologousSeq/', args.data_file + '_embeddings_negtive.json')

        # 尝试加载正样本 JSON 文件
        try:
            with open(positive_json_path, 'r', encoding='utf-8') as f:
                positive_data = json.load(f)
                # 将正样本数据合并到 _cached_data 中
                # 假设 positive_data 是字典，直接更新 _cached_data
                if isinstance(positive_data, dict):
                    _cached_data.update(positive_data)
                else:
                    raise ValueError("Positive JSON file does not contain a dictionary.")
        except FileNotFoundError:
            raise FileNotFoundError(f"Positive JSON file not found: {positive_json_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format in positive file: {positive_json_path}")

        # 尝试加载负样本 JSON 文件
        try:
            with open(negative_json_path, 'r', encoding='utf-8') as f:
                negative_data = json.load(f)
                # 将负样本数据合并到 _cached_data 中
                # 假设 negative_data 是字典，直接更新 _cached_data
                if isinstance(negative_data, dict):
                    _cached_data.update(negative_data)
                else:
                    raise ValueError("Negative JSON file does not contain a dictionary.")
        except FileNotFoundError:
            raise FileNotFoundError(f"Negative JSON file not found: {negative_json_path}")
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON format in negative file: {negative_json_path}")

        # 可选：打印合并后的数据量，用于调试
        # print(f"Merged _cached_data contains {len(_cached_data)} entries.")

    # ======================
    # 序列查询逻辑
    # ======================
    # 如果序列中不包含 'N'，直接查询
    if 'N' not in sequence:
        if sequence in _cached_data:
            return _cached_data[sequence]
        else:
            raise KeyError(f"Sequence '{sequence}' not found in the JSON data.")

    # 如果序列中包含 'N'，生成所有可能的替换组合
    n_indices = [i for i, base in enumerate(sequence) if base == 'N']
    possible_bases = ['A', 'T', 'C', 'G']
    replacement_combinations = product(possible_bases, repeat=len(n_indices))

    # 遍历所有可能的替换组合
    for combination in replacement_combinations:
        # 构建替换后的序列
        seq_list = list(sequence)
        for idx, base in zip(n_indices, combination):
            seq_list[idx] = base
        replaced_sequence = ''.join(seq_list)

        # 查询替换后的序列
        if replaced_sequence in _cached_data:
            # 可选：记录使用了哪种替换组合（用于调试）
            # print(f"Found match with replacement: {replaced_sequence}")
            return _cached_data[replaced_sequence]

    # 如果所有替换组合都不在 _cached_data 中，抛出 KeyError
    raise KeyError(f"Sequence '{sequence}' and all possible replacements of 'N' not found in the JSON data.")



def getHomologousSequence(args, sequences):
    # 定义正负样本 JSON 字典文件路径
    positive_json_path = os.path.join(args.data_path, 'homologousSeq/', args.data_file + '_postive.json')
    negative_json_path = os.path.join(args.data_path, 'homologousSeq/', args.data_file + '_negtive.json')

    data_dict = load_JsonFile(negative_json_path, positive_json_path)

    homologousSeqs = searchHomologousSequnce(data_dict, sequences)

    processed_homologousSeqs = []
    for homologousSeq in homologousSeqs:
        # 将 '-' 替换为 'N'
        modified_seq = homologousSeq.replace('-', 'N')
        processed_homologousSeqs.append(modified_seq)

    return processed_homologousSeqs



def getTheTopKHomologousSequences(args, transcript_name, k=10):
    """
    获取所有同源序列

    Args:
        args: 包含数据路径和文件名的参数对象
        transcript_names: 转录本名称列表
        k: top k (如果k<=0,则取所有同源序列)

    Returns:
        tuple: (所有同源序列列表, 每个转录本的序列起始索引列表)
    """
    homologousSeqsIndexs = []
    homologousSeqs = []
    homologousSeqsIndex = 0
    for item in transcript_name:
        # 读取正样本或负样本的FASTA文件
        pos_afa_file = os.path.join(args.data_path, "homologousSequence", "pos_fasta", args.data_file, item + ".afa")
        neg_afa_file = os.path.join(args.data_path, "homologousSequence", "neg_fasta", args.data_file, item + ".afa")
        if os.path.exists(pos_afa_file):
            fasta_file = pos_afa_file
        elif os.path.exists(neg_afa_file):
            fasta_file = neg_afa_file
        else:
            # 如果两个文件都不存在，记录警告并跳过
            print(f"Error: No homologous sequence file found for {item}")
            exit()

        homologousSeq = []
        with open(fasta_file, "r") as handle:
            for record in SeqIO.parse(handle, "fasta"):
                # 将序列中的 '-' 替换为 'N'，然后添加到 homologousSeq
                homologousSeq.append(str(record.seq).replace('-', 'N'))
        if len(homologousSeq) > 1:
            homologousSeq = homologousSeq[1:]

        if len(homologousSeq) >= k and k > 0:
            homologousSeq = homologousSeq[:k]

        homologousSeqsIndexs.append(homologousSeqsIndex)
        homologousSeqsIndex += len(homologousSeq)
        homologousSeqs.extend(homologousSeq)

    return homologousSeqs, homologousSeqsIndexs


def generateHomologousSequenceEmbedding(args, homologousSeqs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with timer("Generating homologous sequence embedding"):
        # from transformers import logging
        # logging.set_verbosity_error()
        tokenizer = BertTokenizer.from_pretrained(args.RAGEncoder)
        model = BertModel.from_pretrained(args.RAGEncoder)
        model = model.to(device)
        model = model.eval()
        embeddings = circRNABert(homologousSeqs, model, tokenizer, device, 3)
    embeddings = embeddings.transpose([0, 2, 1])
    return embeddings



def load_JsonFile(negative_json_path, positive_json_path):
    data = {}
    # 尝试加载正样本 JSON 文件
    try:
        with open(positive_json_path, 'r', encoding='utf-8') as f:
            positive_data = json.load(f)
            if isinstance(positive_data, dict):
                data.update(positive_data)
            else:
                raise ValueError("Positive JSON file does not contain a dictionary.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Positive JSON file not found: {positive_json_path}")
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON format in positive file: {positive_json_path}")
    # 尝试加载负样本 JSON 文件
    try:
        with open(negative_json_path, 'r', encoding='utf-8') as f:
            negative_data = json.load(f)
            if isinstance(negative_data, dict):
                data.update(negative_data)
            else:
                raise ValueError("Negative JSON file does not contain a dictionary.")
    except FileNotFoundError:
        raise FileNotFoundError(f"Negative JSON file not found: {negative_json_path}")
    except json.JSONDecodeError:
        raise ValueError(f"Invalid JSON format in negative file: {negative_json_path}")

    return data



def searchHomologousSequnce(data_dict, sequences):
    homologous_sequences = []
    flag = False
    for sequence in sequences:
        # ======================
        # 序列查询逻辑
        # ======================
        # 如果序列中不包含 'N'，直接查询
        if 'N' not in sequence:
            if sequence in data_dict:
                homologous_sequences.append(data_dict[sequence])
                flag = True
            else:
                raise KeyError(f"Sequence '{sequence}' not found in the JSON data.")
        else:
            # 如果序列中包含 'N'，生成所有可能的替换组合
            n_indices = [i for i, base in enumerate(sequence) if base == 'N']
            possible_bases = ['A', 'T', 'C', 'G']
            replacement_combinations = product(possible_bases, repeat=len(n_indices))

            # 遍历所有可能的替换组合
            for combination in replacement_combinations:
                # 构建替换后的序列
                seq_list = list(sequence)
                for idx, base in zip(n_indices, combination):
                    seq_list[idx] = base
                replaced_sequence = ''.join(seq_list)

                # 查询替换后的序列
                if replaced_sequence in data_dict:
                    homologous_sequences.append(data_dict[replaced_sequence])
                    flag = True
                    break

        if not flag:
            # 如果所有替换组合都不在 _cached_data 中，抛出 KeyError
            raise KeyError(f"Sequence '{sequence}' and all possible replacements of 'N' not found in the JSON data.")

    return homologous_sequences



@contextmanager
def timer(name):
    start = time.time()
    print(f"[{name}] 开始...")
    yield
    end = time.time()
    print(f"[{name}] 结束，耗时: {end - start:.4f} 秒")