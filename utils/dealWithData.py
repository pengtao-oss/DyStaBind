import os

import numpy as np
from torch.utils.data import Dataset



def read_fasta_files(positive_dir, negative_dir, prefix):
    """
    从指定目录读取Fasta文件，并进行处理。

    :param positive_dir: 正样本文件所在的目录
    :param negative_dir: 负样本文件所在的目录
    :param prefix: 文件名前缀
    :return: 处理后的标识符和one-hot编码的RNA二级结构标注列表
    """
    positive_file = os.path.join(positive_dir, f"{prefix}_positive.fasta")
    negative_file = os.path.join(negative_dir, f"{prefix}_negtive.fasta")

    # 读取正样本文件
    with open(positive_file, 'r') as file:
        positive_sequences = process_fasta(file)

    # 读取负样本文件
    with open(negative_file, 'r') as file:
        negative_sequences = process_fasta(file)

    return positive_sequences + negative_sequences



def process_fasta(file):
    encodes = []
    i = 0
    for line in file:
        if i == 0 or i == 1 or i == 2:
            i = i + 1
            continue
        structure = line.strip()
        one_hot = one_hot_encode(structure)
        encodes.append(one_hot)
        i = 0
    return encodes



def one_hot_encode(structure):
    encoding = {'F': 0, 'S': 1, 'I': 2, 'H': 3, 'M': 4, 'T': 5}
    one_hot = np.zeros((len(structure), 6), dtype=int)
    for i, char in enumerate(structure):
        one_hot[i, encoding[char]] = 1
    return one_hot

class myDataset(Dataset):
    def __init__(self, structure, z_curve, icSHAPE, bert_embedding, label):
        self.structure = structure
        self.z_curve = z_curve
        self.icSHAPE = icSHAPE
        self.bert_embedding = bert_embedding
        self.label = label

    def __getitem__(self, index):
        # 初始化变量
        structure = z_curve = icSHAPE = bert_embedding = label = np.array([])
        # 检查索引是否超出范围
        if index >= len(self.label):
            raise IndexError("Index out of range")
        if len(self.structure) > 0:
            structure = self.structure[index]
        if len(self.z_curve) > 0:
            z_curve = self.z_curve[index]
        if len(self.icSHAPE) > 0:
            icSHAPE = self.icSHAPE[index]
        if len(self.bert_embedding) > 0:
            bert_embedding = self.bert_embedding[index]
        label = self.label[index]

        return structure, z_curve, icSHAPE, bert_embedding, label

    def __len__(self):
        return len(self.label)


class myDataset2(Dataset):
    def __init__(self, structure, z_curve, icSHAPE, bert_embedding, label, HSeq):
        self.structure = structure
        self.z_curve = z_curve
        self.icSHAPE = icSHAPE
        self.bert_embedding = bert_embedding
        # self.sequences = sequences
        self.label = label
        self.HSeq = HSeq

    def __getitem__(self, index):
        # 初始化变量
        structure = z_curve = icSHAPE = bert_embedding = sequence = label = HSeq = np.array([])
        # 检查索引是否超出范围
        if index >= len(self.label):
            raise IndexError("Index out of range")
        if len(self.structure) > 0:
            structure = self.structure[index]
        if len(self.z_curve) > 0:
            z_curve = self.z_curve[index]
        if len(self.icSHAPE) > 0:
            icSHAPE = self.icSHAPE[index]
        if len(self.bert_embedding) > 0:
            bert_embedding = self.bert_embedding[index]
        # if len(self.sequences) > 0:
        #     sequence = self.sequences[index]
        label = self.label[index]
        HSeq = self.HSeq[index]

        return structure, z_curve, icSHAPE, bert_embedding, label, HSeq

    def __len__(self):
        return len(self.label)


class myDataset3(Dataset):
    # def __init__(self, z_curve, icSHAPE, bert_embedding, HSeq, label):
    def __init__(self, z_curve, icSHAPE, bert_embedding, label, t_index):
        self.z_curve = z_curve
        self.icSHAPE = icSHAPE
        self.bert_embedding = bert_embedding
        self.label = label
        # self.HSeq = HSeq
        self.t_index = t_index

    def __getitem__(self, index):
        # 初始化变量
        # z_curve = icSHAPE = bert_embedding = HSeq = np.array([])
        z_curve = icSHAPE = bert_embedding = np.array([])
        # 检查索引是否超出范围
        if index >= len(self.label):
            raise IndexError("Index out of range")
        if len(self.z_curve) > 0:
            z_curve = self.z_curve[index]
        if len(self.icSHAPE) > 0:
            icSHAPE = self.icSHAPE[index]
        if len(self.bert_embedding) > 0:
            bert_embedding = self.bert_embedding[index]
        # if len(self.HSeq) > 0:
        #     HSeq = self.HSeq[index]
        t_index = self.t_index[index]
        label = self.label[index]

        # return z_curve, icSHAPE, bert_embedding, HSeq, label
        return z_curve, icSHAPE, bert_embedding, label, t_index

    def __len__(self):
        return len(self.label)



def split_dataset(data1, data2, data3, data4, targets, valid_frac=0.2):
    ind0 = np.where(targets < 0.5)[0]
    ind1 = np.where(targets >= 0.5)[0]

    n_neg = int(len(ind0) * valid_frac)
    n_pos = int(len(ind1) * valid_frac)

    shuf_neg = np.random.permutation(len(ind0))
    shuf_pos = np.random.permutation(len(ind1))

    X_train1 = X_train2 = X_train3 = X_train4 = Y_train = []
    X_test1 = X_test2 = X_test3 = X_test4 = Y_test = []
    test_indices1 = test_indices2 = test_indices3 = test_indices4 = test_labels_indices = []

    if len(data1) > 0:
        X_train1 = np.concatenate((data1[ind1[shuf_pos[n_pos:]]], data1[ind0[shuf_neg[n_neg:]]]))
        # X_test1 = data1[ind1[shuf_pos[:n_pos]]]
        # test_indices1 = ind1[shuf_pos[:n_pos]]
        X_test1 = np.concatenate((data1[ind1[shuf_pos[:n_pos]]], data1[ind0[shuf_neg[:n_neg]]]))
        test_indices1 = np.concatenate((ind1[shuf_pos[:n_pos]], ind0[shuf_neg[:n_neg]]))
    if len(data2) > 0:
        X_train2 = np.concatenate((data2[ind1[shuf_pos[n_pos:]]], data2[ind0[shuf_neg[n_neg:]]]))
        # X_test2 = data2[ind1[shuf_pos[:n_pos]]]
        # test_indices2 = ind1[shuf_pos[:n_pos]]
        X_test2 = np.concatenate((data2[ind1[shuf_pos[:n_pos]]], data2[ind0[shuf_neg[:n_neg]]]))
        test_indices2 = np.concatenate((ind1[shuf_pos[:n_pos]], ind0[shuf_neg[:n_neg]]))
    if len(data3) > 0:
        X_train3 = np.concatenate((data3[ind1[shuf_pos[n_pos:]]], data3[ind0[shuf_neg[n_neg:]]]))
        # X_test3 = data3[ind1[shuf_pos[:n_pos]]]
        # test_indices3 = ind1[shuf_pos[:n_pos]]
        X_test3 = np.concatenate((data3[ind1[shuf_pos[:n_pos]]], data3[ind0[shuf_neg[:n_neg]]]))
        test_indices3 = np.concatenate((ind1[shuf_pos[:n_pos]], ind0[shuf_neg[:n_neg]]))
    if len(data4) > 0:
        X_train4 = np.concatenate((data4[ind1[shuf_pos[n_pos:]]], data4[ind0[shuf_neg[n_neg:]]]))
        # X_test4 = data4[ind1[shuf_pos[:n_pos]]]
        # test_indices4 = ind1[shuf_pos[:n_pos]]
        X_test4 = np.concatenate((data4[ind1[shuf_pos[:n_pos]]], data4[ind0[shuf_neg[:n_neg]]]))
        test_indices4 = np.concatenate((ind1[shuf_pos[:n_pos]], ind0[shuf_neg[:n_neg]]))
    if len(targets) > 0:
        Y_train = np.concatenate((targets[ind1[shuf_pos[n_pos:]]], targets[ind0[shuf_neg[n_neg:]]]))
        # Y_test = targets[ind1[shuf_pos[:n_pos]]]
        # test_labels_indices = ind1[shuf_pos[:n_pos]]
        Y_test = np.concatenate((targets[ind1[shuf_pos[:n_pos]]], targets[ind0[shuf_neg[:n_neg]]]))
        test_labels_indices = np.concatenate((ind1[shuf_pos[:n_pos]], ind0[shuf_neg[:n_neg]]))

    train = [X_train1, X_train2, X_train3, X_train4, Y_train]
    test = [X_test1, X_test2, X_test3, X_test4, Y_test]
    test_indices = [test_indices1, test_indices2, test_indices3, test_indices4, test_labels_indices]
    return train, test, test_indices

def split_dataset2(data1, data2, data3, data4, data5, targets, data6, valid_frac=0.2):
    ind0 = np.where(targets < 0.5)[0]
    ind1 = np.where(targets >= 0.5)[0]

    # print(ind1)

    n_neg = int(len(ind0) * valid_frac)
    n_pos = int(len(ind1) * valid_frac)

    shuf_neg = np.random.permutation(len(ind0))
    shuf_pos = np.random.permutation(len(ind1))


    X_train1 = X_train2 = X_train3 = X_train4 = X_train5 = Y_train = []
    X_test1 = X_test2 = X_test3 = X_test4 = X_test5 = Y_test = []

    if len(data1) > 0:
        X_train1 = np.concatenate((data1[ind1[shuf_pos[n_pos:]]], data1[ind0[shuf_neg[n_neg:]]]))
        X_test1 = np.concatenate((data1[ind1[shuf_pos[:n_pos]]], data1[ind0[shuf_neg[:n_neg]]]))
    if len(data2) > 0:
        X_train2 = np.concatenate((data2[ind1[shuf_pos[n_pos:]]], data2[ind0[shuf_neg[n_neg:]]]))
        X_test2 = np.concatenate((data2[ind1[shuf_pos[:n_pos]]], data2[ind0[shuf_neg[:n_neg]]]))
    if len(data3) > 0:
        # print(ind1[shuf_pos[n_pos:]])
        # print(ind0[shuf_neg[n_neg:]])
        X_train3 = np.concatenate((data3[ind1[shuf_pos[n_pos:]]], data3[ind0[shuf_neg[n_neg:]]]))
        X_test3 = np.concatenate((data3[ind1[shuf_pos[:n_pos]]], data3[ind0[shuf_neg[:n_neg]]]))
    if len(data4) > 0:
        X_train4 = np.concatenate((data4[ind1[shuf_pos[n_pos:]]], data4[ind0[shuf_neg[n_neg:]]]))
        X_test4 = np.concatenate((data4[ind1[shuf_pos[:n_pos]]], data4[ind0[shuf_neg[:n_neg]]]))
    if len(data5) > 0:
        X_train5 = np.concatenate((data5[ind1[shuf_pos[n_pos:]]], data5[ind0[shuf_neg[n_neg:]]]))
        X_test5 = np.concatenate((data5[ind1[shuf_pos[:n_pos]]], data5[ind0[shuf_neg[:n_neg]]]))

    X_train6 = np.concatenate((data6[ind1[shuf_pos[n_pos:]]], data6[ind0[shuf_neg[n_neg:]]]))
    X_test6 = np.concatenate((data6[ind1[shuf_pos[:n_pos]]], data6[ind0[shuf_neg[:n_neg]]]))

    if len(targets) > 0:
        Y_train = np.concatenate((targets[ind1[shuf_pos[n_pos:]]], targets[ind0[shuf_neg[n_neg:]]]))
        Y_test = np.concatenate((targets[ind1[shuf_pos[:n_pos]]], targets[ind0[shuf_neg[:n_neg]]]))

    train = [X_train1, X_train2, X_train3, X_train4, X_train5, Y_train, X_train6]
    test = [X_test1, X_test2, X_test3, X_test4, X_test5, Y_test, X_test6]
    return train, test

# def split_dataset3(data1, data2, data3, data4, targets, valid_frac=0.2):
def split_dataset3(data1, data2, data3, targets, valid_frac=0.2):
    ind0 = np.where(targets < 0.5)[0]
    ind1 = np.where(targets >= 0.5)[0]

    # print(ind1)

    n_neg = int(len(ind0) * valid_frac)
    n_pos = int(len(ind1) * valid_frac)

    shuf_neg = np.random.permutation(len(ind0))
    shuf_pos = np.random.permutation(len(ind1))


    # X_train1 = X_train2 = X_train3 = X_train4 = Y_train = []
    # X_test1 = X_test2 = X_test3 = X_test4 = Y_test = []
    X_train1 = X_train2 = X_train3 = Y_train = []
    X_test1 = X_test2 = X_test3 = Y_test = []
    train_index = test_index = []

    if len(data1) > 0:
        X_train1 = np.concatenate((data1[ind1[shuf_pos[n_pos:]]], data1[ind0[shuf_neg[n_neg:]]]))
        X_test1 = np.concatenate((data1[ind1[shuf_pos[:n_pos]]], data1[ind0[shuf_neg[:n_neg]]]))
    if len(data2) > 0:
        X_train2 = np.concatenate((data2[ind1[shuf_pos[n_pos:]]], data2[ind0[shuf_neg[n_neg:]]]))
        X_test2 = np.concatenate((data2[ind1[shuf_pos[:n_pos]]], data2[ind0[shuf_neg[:n_neg]]]))
    if len(data3) > 0:
        X_train3 = np.concatenate((data3[ind1[shuf_pos[n_pos:]]], data3[ind0[shuf_neg[n_neg:]]]))
        X_test3 = np.concatenate((data3[ind1[shuf_pos[:n_pos]]], data3[ind0[shuf_neg[:n_neg]]]))
    # if len(data4) > 0:
    #     X_train4 = np.concatenate((data4[ind1[shuf_pos[n_pos:]]], data4[ind0[shuf_neg[n_neg:]]]))
    #     X_test4 = np.concatenate((data4[ind1[shuf_pos[:n_pos]]], data4[ind0[shuf_neg[:n_neg]]]))
    if len(targets) > 0:
        Y_train = np.concatenate((targets[ind1[shuf_pos[n_pos:]]], targets[ind0[shuf_neg[n_neg:]]]))
        Y_test = np.concatenate((targets[ind1[shuf_pos[:n_pos]]], targets[ind0[shuf_neg[:n_neg]]]))
        train_index = np.concatenate((ind1[shuf_pos[n_pos:]], ind0[shuf_neg[n_neg:]]))
        test_index = np.concatenate((ind1[shuf_pos[:n_pos]], ind0[shuf_neg[:n_neg]]))

    # train = [X_train1, X_train2, X_train3, X_train4, Y_train]
    # test = [X_test1, X_test2, X_test3, X_test4, Y_test]
    train = [X_train1, X_train2, X_train3, Y_train]
    test = [X_test1, X_test2, X_test3, Y_test]
    return train, test, train_index, test_index