import numpy as np
import torch
from torch.utils.data import DataLoader

from utils import metrics



def train(model, device, train_loader, criterion, optimizer, batch_size):
    model.train()
    met = metrics.MLMetrics(objective='binary')
    for batch_idx, (x0, x1, x2, x3, y0) in enumerate(train_loader):
        X0, X1, X2, X3, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                             x3.float().to(device), y0.float().to(device))
        # 全零或全一的情况跳过本次循环
        if y0.sum() == 0 or y0.sum() == batch_size:
            continue
        optimizer.zero_grad()
        output = model(X0, X1, X2, X3, device)
        loss = criterion(output, y)
        prob = torch.sigmoid(output)
        # prob = output

        y_np = y.to(device='cpu', dtype=torch.long).detach().numpy()
        p_np = prob.to(device='cpu').detach().numpy()
        met.update(y_np, p_np, [loss.item()])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()

    # # 每个epoch循环两次
    # for pass_num in range(2):
    #     if pass_num > 1:
    #         # 创建新的迭代器以实现重新打乱
    #         train_loader = DataLoader(
    #             dataset=train_loader.dataset,
    #             batch_size=train_loader.batch_size,
    #             shuffle=True,  # 确保设置为True以重新打乱
    #             num_workers=train_loader.num_workers,
    #             drop_last=getattr(train_loader, 'drop_last', False)
    #         )
    #
    #     for batch_idx, (x0, x1, x2, x3, y0) in enumerate(train_loader):
    #         X0, X1, X2, X3, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
    #                              x3.float().to(device), y0.float().to(device))
    #         # 全零或全一的情况跳过本次循环
    #         if y0.sum() == 0 or y0.sum() == batch_size:
    #             continue
    #         optimizer.zero_grad()
    #         output = model(X0, X1, X2, X3, device)
    #         loss = criterion(output, y)
    #         prob = torch.sigmoid(output)
    #         # prob = output
    #
    #         y_np = y.to(device='cpu', dtype=torch.long).detach().numpy()
    #         p_np = prob.to(device='cpu').detach().numpy()
    #         met.update(y_np, p_np, [loss.item()])
    #         loss.backward()
    #         torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    #         optimizer.step()

    return met



def validate(model, device, test_loader, criterion):
    model.eval()
    y_all = []
    p_all = []
    l_all = []
    with (torch.no_grad()):
        for batch_idx, (x0, x1, x2, x3, y0) in enumerate(test_loader):
            X0, X1, X2, X3, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                                 x3.float().to(device), y0.float().to(device))
            output = model(X0, X1, X2, X3, device)
            loss = criterion(output, y)
            prob = torch.sigmoid(output)  # 将输出控制到[0,1]

            y_np = y.to(device='cpu', dtype=torch.long).numpy()
            p_np = prob.to(device='cpu').numpy()
            l_np = loss.item()

            y_all.append(y_np)
            p_all.append(p_np)
            l_all.append(l_np)

    y_all = np.concatenate(y_all)
    p_all = np.concatenate(p_all)
    l_all = np.array(l_all)

    met = metrics.MLMetrics(objective='binary')
    met.update(y_all, p_all, [l_all.mean()])  # 使用标签y和prob来判断

    return met, y_all, p_all



def train2(model, device, train_loader, criterion, optimizer, batch_size):
    model.train()
    met = metrics.MLMetrics(objective='binary')
    for batch_idx, (x0, x1, x2, x3, y0, X5) in enumerate(train_loader):
        # X0, X1, X2, X3, SEQUNENCES, y, X5 = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
        #                      x3.float().to(device), sequences, y0.float().to(device), X5.float().to(device))
        X0, X1, X2, X3, y, X5 = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                                             x3.float().to(device), y0.float().to(device), X5)
        # 全零或全一的情况跳过本次循环
        if y0.sum() == 0 or y0.sum() == batch_size:
            continue
        optimizer.zero_grad()
        output = model(X1, X2, X3, X5, device)
        loss = criterion(output, y)
        prob = torch.sigmoid(output)
        # prob = output

        y_np = y.to(device='cpu', dtype=torch.long).detach().numpy()
        p_np = prob.to(device='cpu').detach().numpy()
        met.update(y_np, p_np, [loss.item()])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if batch_idx%10 ==0:
            print(f"batch:{batch_idx}")
    return met



def validate2(model, device, test_loader, criterion):
    model.eval()
    y_all = []
    p_all = []
    l_all = []
    with (torch.no_grad()):
        for batch_idx, (x0, x1, x2, x3, y0, X5) in enumerate(test_loader):
            # X0, X1, X2, X3, SEQUNENCES, y, X5 = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
            #                      x3.float().to(device), sequences, y0.float().to(device), X5.float().to(device))
            X0, X1, X2, X3, y, X5 = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                                                 x3.float().to(device), y0.float().to(device), X5)
            output = model(X1, X2, X3, X5, device)
            loss = criterion(output, y)
            prob = torch.sigmoid(output)  # 将输出控制到[0,1]

            y_np = y.to(device='cpu', dtype=torch.long).numpy()
            p_np = prob.to(device='cpu').numpy()
            l_np = loss.item()

            y_all.append(y_np)
            p_all.append(p_np)
            l_all.append(l_np)

    y_all = np.concatenate(y_all)
    p_all = np.concatenate(p_all)
    l_all = np.array(l_all)

    met = metrics.MLMetrics(objective='binary')
    met.update(y_all, p_all, [l_all.mean()])  # 使用标签y和prob来判断

    return met, y_all, p_all



# def train3(model, device, train_loader, criterion, optimizer, batch_size):
def train3(model, device, train_loader, criterion, optimizer, rag_feature, homologous_seqs_indexs, batch_size):
    model.train()
    met = metrics.MLMetrics(objective='binary')
    for batch_idx, (x0, x1, x2, x3, y0) in enumerate(train_loader):
        X0, X1, X2, X3, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                                             x3.float().to(device), y0.float().to(device))
    for batch_idx, (x0, x1, x2, y0, t_index) in enumerate(train_loader):
        X0, X1, X2, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                                             y0.float().to(device))
        # 全零或全一的情况跳过本次循环
        if y0.sum() == 0 or y0.sum() == batch_size:
            continue
        optimizer.zero_grad()
        # output = model(X0, X1, X2, X3, device)
        output = model(X0, X1, X2, device, rag_feature, homologous_seqs_indexs, t_index)
        loss = criterion(output, y)
        prob = torch.sigmoid(output)

        y_np = y.to(device='cpu', dtype=torch.long).detach().numpy()
        p_np = prob.to(device='cpu').detach().numpy()
        met.update(y_np, p_np, [loss.item()])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()

    # 每个epoch循环两次
    # for pass_num in range(4):
    #     # 如果是第二次遍历且支持打乱，重新创建迭代器以获得新的打乱顺序
    #     if pass_num > 1:
    #         # 创建新的迭代器以实现重新打乱
    #         train_loader = DataLoader(
    #             dataset=train_loader.dataset,
    #             batch_size=train_loader.batch_size,
    #             shuffle=True,  # 确保设置为True以重新打乱
    #             num_workers=train_loader.num_workers,
    #             drop_last=getattr(train_loader, 'drop_last', False)
    #         )
    #
    #     for batch_idx, (x0, x1, x2, y0, t_index) in enumerate(train_loader):
    #         X0, X1, X2, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
    #                          y0.float().to(device))
    #         # 全零或全一的情况跳过本次循环
    #         if y0.sum() == 0 or y0.sum() == batch_size:
    #             continue
    #         optimizer.zero_grad()
    #         output = model(X0, X1, X2, device, rag_feature, homologous_seqs_indexs, t_index)
    #         loss = criterion(output, y)
    #         prob = torch.sigmoid(output)
    #
    #         y_np = y.to(device='cpu', dtype=torch.long).detach().numpy()
    #         p_np = prob.to(device='cpu').detach().numpy()
    #         met.update(y_np, p_np, [loss.item()])
    #         loss.backward()
    #         torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
    #         optimizer.step()

    return met



# def validate3(model, device, test_loader, criterion):
def validate3(model, device, test_loader, criterion, rag_feature, homologous_seqs_indexs):
    model.eval()
    y_all = []
    p_all = []
    l_all = []
    with (torch.no_grad()):
        # for batch_idx, (x0, x1, x2, x3, y0) in enumerate(test_loader):
        #     X0, X1, X2, X3, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
        #                                          x3.float().to(device), y0.float().to(device))
        #     output = model(X0, X1, X2, X3, device)
        for batch_idx, (x0, x1, x2, y0, t_index) in enumerate(test_loader):
            X0, X1, X2, y = (x0.float().to(device), x1.float().to(device), x2.float().to(device),
                                                 y0.float().to(device))
            output = model(X0, X1, X2, device, rag_feature, homologous_seqs_indexs, t_index)
            loss = criterion(output, y)
            prob = torch.sigmoid(output)  # 将输出控制到[0,1]

            y_np = y.to(device='cpu', dtype=torch.long).numpy()
            p_np = prob.to(device='cpu').numpy()
            l_np = loss.item()

            y_all.append(y_np)
            p_all.append(p_np)
            l_all.append(l_np)

    y_all = np.concatenate(y_all)
    p_all = np.concatenate(p_all)
    l_all = np.array(l_all)

    met = metrics.MLMetrics(objective='binary')
    met.update(y_all, p_all, [l_all.mean()])  # 使用标签y和prob来判断

    return met, y_all, p_all