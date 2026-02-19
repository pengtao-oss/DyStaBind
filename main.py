import argparse
import os
import subprocess

import numpy as np
import pandas as pd
import torch
from torch import nn

from torch.utils.data.dataloader import DataLoader
from transformers import BertTokenizer, BertModel

from Model.DyStaBind import DyStaBind
from utils.dealWithData import read_fasta_files, split_dataset, myDataset
from utils.gen_bert_embedding import circRNABert
from utils.trainAndValidate import train, validate
from utils.utils import GradualWarmupScheduler, param_num, read_csv, save_result, save_roc_curves, save_middel_result, \
    getLabel, log_print, fix_seed
from Model.DyStaBind import DyStaBind

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def main(args):
    fix_seed(args.seed)  # fix seed

    z_curve = {'name': [], 'feature': [], 'label': []}
    structure = []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_name = args.data_file

    item = ""
    if args.structure:
        item = item + "_structure"
    if args.z_curve:
        item = item + "_z_curve"
    if args.icSHAPE:
        item = item + "_icSHAPE"
    if args.BERTEmbedding:
        item = item + "_BERTEmbedding"
    item = item + "_drop" + str(args.data_dropout)

    if args.train:
        if args.structure:
            positive_fasta_dir = "./dataset/Fasta/seq_struct/positive"
            negative_fasta_dir = "./dataset/Fasta/seq_struct/negative"
            structure = read_fasta_files(positive_fasta_dir, negative_fasta_dir, args.data_file)
            structure = np.array(structure).transpose([0, 2, 1])

        if args.z_curve:
            file_path = args.data_path + '/otherfeature/Z_CurveEncode/' + args.data_file + '_ZcurveEncode.csv'
            z_curve_df = pd.read_csv(file_path, sep=',', header=None)
            for i in range(len(z_curve_df)):
                z_curve['name'].append([z_curve_df.iloc[i][0]])
                z_curve['label'].append([z_curve_df.iloc[i].iloc[-1]])
                z_curve['feature'].append(z_curve_df.iloc[i].iloc[1:-1].tolist())
            z_curve['name'] = np.array(z_curve['name'])
            z_curve['label'] = np.array(z_curve['label'])
            z_curve['feature'] = np.array(z_curve['feature']).reshape((len(z_curve['feature']), 3, 101))
        else:
            z_curve['feature'] = np.array(z_curve['feature'])
        file_path = args.data_path + "/clip_data/" + args.data_file + ".tsv"
        sequences, structs, label = read_csv(file_path)
        bert_embedding = []
        if args.BERTEmbedding:
            bert_model_path = args.BERT_model_path
            tokenizer = BertTokenizer.from_pretrained(bert_model_path, do_lower_case=False)
            model = BertModel.from_pretrained(bert_model_path)
            model = model.to(device)
            model = model.eval()
            bert_embedding = circRNABert(list(sequences), model, tokenizer, device, 3)  # (N, 99, 768)
            bert_embedding = bert_embedding.transpose([0, 2, 1])  # (N, 768, 99)
        icSHAPE_Feature = []
        if args.icSHAPE:
            icSHAPE_Feature = np.zeros((len(structs), 1, 101))  # (N, 1, 101)
            for i in range(len(structs)):
                struct = structs[i].split(',')
                ti = [float(t) for t in struct]
                ti = np.array(ti).reshape(1, -1)
                icSHAPE_Feature[i] = np.concatenate([ti], axis=0)
        label = getLabel(args, z_curve, label)

        ([train_structure, train_z_curve, train_emb, train_icshape, train_label],
         [test_structure, test_z_curve, test_emb, test_icshape, test_label], test_indexs) \
        = split_dataset(structure, z_curve['feature'], bert_embedding, icSHAPE_Feature, label)
        train_set = myDataset(train_structure, train_z_curve, train_emb, train_icshape, train_label)
        test_set = myDataset(test_structure, test_z_curve, test_emb, test_icshape, test_label)

        train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

        model = DyStaBind(data_dropout=args.data_dropout, mutiscale_dropout=0.1, sequenceLengthdim=99,
                      args=args).to(device)

        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2))
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999), weight_decay=1e-6)
        scheduler = GradualWarmupScheduler(optimizer, multiplier=8, total_epoch=float(200), after_scheduler=None)

        best_auc = 0
        best_acc = 0
        best_epoch = 0
        best_roc = None
        train_auc_list = []
        train_acc_list = []
        train_epoch_list = []
        test_auc_list = []
        test_acc_list = []
        test_epoch_list = []
        a = best_auc * 0.7 + best_acc * 0.3  # best_auc和best_acc的权重和

        model_save_path = args.model_save_path + "/temp"

        if not os.path.exists(model_save_path):
            os.makedirs(model_save_path)

        early_stopping = args.early_stopping

        param_num(model)
        for epoch in range(1, 200):
            t_met = train(model, device, train_loader, criterion, optimizer, batch_size=32)
            v_met, _, _ = validate(model, device, test_loader, criterion)
            scheduler.step()
            lr = scheduler.get_lr()[0]
            color_best = 'green'
            train_auc_list.append(t_met.auc)
            train_acc_list.append(t_met.acc)
            train_epoch_list.append(epoch)
            test_auc_list.append(v_met.auc)
            test_acc_list.append(v_met.acc)
            test_epoch_list.append(epoch)
            b = v_met.auc * 0.7 + v_met.acc * 0.3  # 当前auc和acc的权重和
            # if best_auc < v_met.auc:
            if a < b:
                a = b
                best_roc = v_met.roc_curves[0][0]
                best_auc = v_met.auc
                best_acc = v_met.acc
                best_epoch = epoch
                color_best = 'red'
                path_name = os.path.join(model_save_path, file_name + item +'.pth')
                torch.save(model.state_dict(), path_name)
            if epoch - best_epoch > early_stopping:
                print("Early stop at %d, %s " % (epoch, 'DyStaBind'))
                break
            line = '{} \t Train Epoch: {}     avg.loss: {:.4f} Acc: {:.4f}, AUC: {:.4f} lr: {:.6f}'.format(
                file_name, epoch, t_met.other[0], t_met.acc, t_met.auc, lr)
            log_print(line, color='green', attrs=['bold'])

            line = '{} \t Test  Epoch: {}     avg.loss: {:.4f} Acc: {:.4f}, AUC: {:.4f} ({:.4f}) {}'.format(
                file_name, epoch, v_met.other[0], v_met.acc, v_met.auc, best_auc, best_epoch)
            log_print(line, color=color_best, attrs=['bold'])

        print("{} auc: {:.4f} acc: {:.4f}".format(file_name, best_auc, best_acc))

        results_file = args.output_dir + f"/results{item}.csv"
        flag = save_result(best_acc, best_auc, file_name, results_file)
        if flag:
            testIndexs_path = args.output_dir + "/testDataset_Index/testIndex" + item
            if not os.path.exists(testIndexs_path):
                os.makedirs(testIndexs_path)

            command = "mv " + model_save_path + "/" + file_name + item + ".pth " + args.model_save_path
            subprocess.run(command, shell=True)
            save_roc_curves(best_roc, args.output_dir, file_name, str(args.data_dropout), item)

            train_middel_result_path = args.middel_results_save_path + "/train/middelResults" + item
            # 检查目录是否存在
            if not os.path.exists(train_middel_result_path):
                # 如果目录不存在，则创建目录
                os.makedirs(train_middel_result_path)
                print(f"目录 {train_middel_result_path} 不存在，已创建成功！")
            train_middel_results_file = train_middel_result_path + '/' + args.data_file + ".csv"
            save_middel_result(train_auc_list, train_acc_list, train_epoch_list, train_middel_results_file)

            test_middel_result_path = args.middel_results_save_path + "/test/middelResults" + item
            # 检查目录是否存在
            if not os.path.exists(test_middel_result_path):
                # 如果目录不存在，则创建目录
                os.makedirs(test_middel_result_path)
                print(f"目录 {test_middel_result_path} 不存在，已创建成功！")
            test_middel_result_file = test_middel_result_path + '/' + args.data_file + ".csv"
            save_middel_result(test_auc_list, test_acc_list, test_epoch_list, test_middel_result_file)



    if args.validate:
        if args.structure:
            positive_fasta_dir = "./dataset/Fasta/seq_struct/positive"
            negative_fasta_dir = "./dataset/Fasta/seq_struct/negative"
            structure = read_fasta_files(positive_fasta_dir, negative_fasta_dir, args.data_file)
            structure = np.array(structure).transpose([0, 2, 1])

        if args.z_curve:
            file_path = args.data_path + '/otherfeature/Z_CurveEncode/' + args.data_file + '_ZcurveEncode.csv'
            z_curve_df = pd.read_csv(file_path, sep=',', header=None)
            for i in range(len(z_curve_df)):
                z_curve['name'].append([z_curve_df.iloc[i][0]])
                z_curve['label'].append([z_curve_df.iloc[i].iloc[-1]])
                z_curve['feature'].append(z_curve_df.iloc[i].iloc[1:-1].tolist())
            z_curve['name'] = np.array(z_curve['name'])
            z_curve['label'] = np.array(z_curve['label'])
            z_curve['feature'] = np.array(z_curve['feature']).reshape((len(z_curve['feature']), 3, 101))
        else:
            z_curve['feature'] = np.array(z_curve['feature'])

        # file_path = "./dataset/clip_data/" + args.data_file + ".tsv"
        file_path = args.data_path + "/clip_data/" + args.data_file + ".tsv"
        sequences, structs, label = read_csv(file_path)
        bert_embedding = []
        if args.BERTEmbedding:
            bert_model_path = args.BERT_model_path
            tokenizer = BertTokenizer.from_pretrained(bert_model_path, do_lower_case=False)
            model = BertModel.from_pretrained(bert_model_path)
            model = model.to(device)
            model = model.eval()
            bert_embedding = circRNABert(list(sequences), model, tokenizer, device, 3)  # (N, 99, 768)
            bert_embedding = bert_embedding.transpose([0, 2, 1])  # (N, 768, 99)

        icSHAPE_Feature = []
        if args.icSHAPE:
            icSHAPE_Feature = np.zeros((len(structs), 1, 101))  # (N, 1, 101)
            for i in range(len(structs)):
                struct = structs[i].split(',')
                ti = [float(t) for t in struct]
                ti = np.array(ti).reshape(1, -1)
                icSHAPE_Feature[i] = np.concatenate([ti], axis=0)

        label = getLabel(args, z_curve, label)

        ([train_structure, train_z_curve, train_emb, train_icshape, train_label],
         [test_structure, test_z_curve, test_emb, test_icshape, test_label], test_indexs) \
            = split_dataset(structure, z_curve['feature'], bert_embedding, icSHAPE_Feature, label)

        test_set = myDataset(test_structure, test_z_curve, test_emb, test_icshape, test_label)
        test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

        model = DyStaBind(data_dropout=args.data_dropout, mutiscale_dropout=0.1, sequenceLengthdim=99,
                          args=args).to(device)
        model_path = os.path.join(args.model_save_path, file_name + item + '.pth')
        # model_path = model_path.replace("_drop"+str(args.data_dropout), "")
        print(model_path)
        if not os.path.exists(model_path):
            print('The model {} does not exist! Please train first!'.format(file_name))
            exit()
        model.load_state_dict(torch.load(model_path), strict=False)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2))

        met, y_all, p_all = validate(model, device, test_loader, criterion)
        predicted_df = pd.DataFrame({
            'Predicted': p_all.flatten(),
            'Actual': y_all.flatten(),
        })
        output_file_path = args.output_dir + f"/{file_name}_Prediction.csv"
        predicted_df.to_csv(output_file_path, index=False)
        print(f"预测结果已成功保存到 {output_file_path}")

        best_auc = met.auc
        best_acc = met.acc
        best_roc = met.roc_curves[0][0]
        print("{} auc: {:.4f} acc: {:.4f}".format(file_name, best_auc, best_acc))

        results_file = args.output_dir + f"/results{item}.csv"
        flag = save_result(best_acc, best_auc, file_name, results_file)
        if flag:
            save_roc_curves(best_roc, args.output_dir, file_name, str(args.data_dropout), item)



    if args.dynamic_validate:   # perform dynamic prediction between K562 cell and HepG2 cell
        # cell_list = ['K562', 'HepG2']
        if file_name.endswith('K562'):
            model_file = file_name.replace('K562', 'HepG2')
        elif file_name.endswith('HepG2'):
            model_file = file_name.replace('HepG2', 'K562')
        else:
            print("Dynamic prediction only performs on K562 cells and HepG2 cells!")
            exit()

        if args.structure:
            positive_fasta_dir = "./dataset/Fasta/seq_struct/positive"
            negative_fasta_dir = "./dataset/Fasta/seq_struct/negative"
            structure = read_fasta_files(positive_fasta_dir, negative_fasta_dir, args.data_file)
            structure = np.array(structure).transpose([0, 2, 1])

        if args.z_curve:
            file_path = args.data_path + '/otherfeature/Z_CurveEncode/' + args.data_file + '_ZcurveEncode.csv'
            z_curve_df = pd.read_csv(file_path, sep=',', header=None)
            for i in range(len(z_curve_df)):
                z_curve['name'].append([z_curve_df.iloc[i][0]])
                z_curve['label'].append([z_curve_df.iloc[i].iloc[-1]])
                z_curve['feature'].append(z_curve_df.iloc[i].iloc[1:-1].tolist())
            z_curve['name'] = np.array(z_curve['name'])
            z_curve['label'] = np.array(z_curve['label'])
            z_curve['feature'] = np.array(z_curve['feature']).reshape((len(z_curve['feature']), 3, 101))
        else:
            z_curve['feature'] = np.array(z_curve['feature'])

        file_path = "./dataset/clip_data/" + args.data_file + ".tsv"
        sequences, structs, label = read_csv(file_path)
        bert_embedding = []
        if args.BERTEmbedding:
            bert_model_path = args.BERT_model_path
            tokenizer = BertTokenizer.from_pretrained(bert_model_path, do_lower_case=False)
            model = BertModel.from_pretrained(bert_model_path)
            model = model.to(device)
            model = model.eval()
            bert_embedding = circRNABert(list(sequences), model, tokenizer, device, 3)  # (N, 99, 768)
            bert_embedding = bert_embedding.transpose([0, 2, 1])  # (N, 768, 99)

        icSHAPE_Feature = []
        if args.icSHAPE:
            icSHAPE_Feature = np.zeros((len(structs), 1, 101))  # (N, 1, 101)
            for i in range(len(structs)):
                struct = structs[i].split(',')
                ti = [float(t) for t in struct]
                ti = np.array(ti).reshape(1, -1)
                icSHAPE_Feature[i] = np.concatenate([ti], axis=0)

        label = getLabel(args, z_curve, label)

        ([train_structure, train_z_curve, train_emb, train_icshape, train_label],
         [test_structure, test_z_curve, test_emb, test_icshape, test_label], test_indexs) \
        = split_dataset(structure, z_curve['feature'], bert_embedding, icSHAPE_Feature, label)

        test_set = myDataset(test_structure, test_z_curve, test_emb, test_icshape, test_label)
        test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

        model = DyStaBind(data_dropout=args.data_dropout, mutiscale_dropout=0.1, sequenceLengthdim=99,
                          args=args).to(device)
        model_path = os.path.join(args.model_save_path, model_file + item + '.pth')
        # model_path = model_path.replace("_drop"+str(args.data_dropout), "")
        print(model_path)
        if not os.path.exists(model_path):
            print('The dynamic predition model {} does not exist! Please train first!'.format(model_file))
            exit()
        model.load_state_dict(torch.load(model_path), strict=False)
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2))

        print('Using {} model to predict {} cell'.format(model_file, file_name))
        met, y_all, p_all = validate(model, device, test_loader, criterion)
        predicted_df = pd.DataFrame({
            'Predicted': p_all.flatten(),
            'Actual': y_all.flatten(),
        })
        output_file_path = args.output_dir + f"/{file_name}_Prediction.csv"
        predicted_df.to_csv(output_file_path, index=False)
        print(f"预测结果已成功保存到 {output_file_path}")

        best_auc = met.auc
        best_acc = met.acc
        best_roc = met.roc_curves[0][0]
        print("{} auc: {:.4f} acc: {:.4f}".format(file_name, best_auc, best_acc))

        results_file = args.output_dir + f"/results{item}.csv"
        flag = save_result(best_acc, best_auc, file_name, results_file)
        if flag:
            save_roc_curves(best_roc, args.output_dir, file_name, str(args.data_dropout), item)




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Welcome to DyStaBind!')
    parser.add_argument('--data_file', default='TIA1_Hela', type=str, help='RBP to train or validate')
    parser.add_argument('--data_path', default='./dataset', type=str, help='The data path')
    parser.add_argument('--model_save_path', default='./results/model', type=str, help='Save the trained model for dynamic prediction')
    parser.add_argument('--output_dir', default='./results/output', type=str,
                        help='Save output directory')
    parser.add_argument('--BERT_model_path', default='./BERT_Model', type=str,
                        help='BERT model path, in case you have another BERT')
    parser.add_argument('--middel_results_save_path', default='./results/middel_results', type=str,
                        help='Middel results(AUC, ACC, Epoch) for each epoch')

    parser.add_argument('--structure', default=False, action='store_true')
    parser.add_argument('--z_curve', default=False, action='store_true')
    parser.add_argument('--icSHAPE', default=False, action='store_true')
    parser.add_argument('--BERTEmbedding', default=False, action='store_true')
    parser.add_argument('--data_dropout', default=0.3, type=float)

    parser.add_argument('--train', default=False, action='store_true')
    parser.add_argument('--validate', default=False, action='store_true')
    parser.add_argument('--dynamic_validate', default=False, action='store_true')

    parser.add_argument('--seed', default=1024, type=int, help='The random seed')
    parser.add_argument('--early_stopping', type=int, default=20)

    args = parser.parse_args()
    main(args)