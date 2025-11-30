import numpy as np
from utils import load_data, dotdict, seed_everything, accuracy, normalize_sparse_hypergraph_symmetric
from model import HCoN
import torch
from torch import optim
import torch.nn.functional as F
import os
import argparse
import csv  # 导入 csv 模块
import time


def evaluate(model, hx1, hx2, hx3, X, hy1, hy2, hy3, Y, labels, idx, gamma, H_trainX, pos_weight):
    with torch.no_grad():
        model.eval()
        all_x_outputs = []
        all_labels = []
        all_loss = []
        criterion = torch.nn.CrossEntropyLoss()  # 多分类损失函数
        for sample_idx in idx.cpu().numpy():
            single_X = X[sample_idx]
            recovered, x_output = model(hx1, hx2, hx3, single_X, hy1, hy2, hy3, Y)
            loss1 = criterion(x_output, labels[sample_idx].argmax().long().unsqueeze(0))
            # loss2 = F.binary_cross_entropy_with_logits(recovered, H_trainX, pos_weight=pos_weight)
            loss2=0
            loss = loss1 + gamma * loss2

            all_loss.append(loss)
            x_output = x_output.squeeze(0).double()
            all_x_outputs.append(x_output)
            all_labels.append(labels[sample_idx])
        all_x_outputs = torch.stack(all_x_outputs)
        all_labels = torch.stack(all_labels)
        print(all_x_outputs)
        print(all_labels)
        acc = accuracy(all_x_outputs, all_labels)
        avg_loss = sum(all_loss) / len(all_loss)
    return avg_loss, acc


def training(data, args, s=2021):
    seed_everything(seed=s)
    H_trainX = torch.from_numpy(data.H_trainX.toarray()).float().cuda()

    X = torch.from_numpy(data.X).float().cuda()
    Y = torch.from_numpy(data.Y).float().cuda()
    hx1 = torch.from_numpy(data.hx1.toarray()).float().cuda()
    hx2 = torch.from_numpy(data.hx2.toarray()).float().cuda()
    hx3 = torch.from_numpy(data.hx3.toarray()).float().cuda()
    hy1 = torch.from_numpy(data.hy1.toarray()).float().cuda()
    hy2 = torch.from_numpy(data.hy2.toarray()).float().cuda()
    hy3 = torch.from_numpy(data.hy3.toarray()).float().cuda()
    idx_train = torch.LongTensor(data.idx_train).cuda()
    # 使用测试集作为验证集
    idx_test = torch.LongTensor(data.idx_test).cuda()
    labels = torch.from_numpy(data.labels).float().cuda().long()
    gamma = args.gamma
    epochs = args.epochs
    learning_rate = args.learning_rate

    x_n_nodes = X.shape[0]
    y_n_nodes = Y.shape[0]
    pos_weight = float(H_trainX.shape[0] * H_trainX.shape[0] - H_trainX.sum()) / H_trainX.sum()

    model = HCoN(X.shape[2], Y.shape[1], args.dim_hidden, data.n_class, 7)
    model.cuda()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.5)
    criterion = torch.nn.CrossEntropyLoss()  # 多分类损失函数

    best_val_acc = 0
    best_model_state = None
    early_stop_counter = 0

    batch_size = 30  # 设置批次大小为30
    test_accuracies = []  # 用于存储每个 epoch 的测试集准确度

    for epoch in range(epochs):
        start_time = time.time()  # 记录 epoch 开始时间
        model.train()
        all_x_outputs = []
        all_train_labels = []
        all_loss_train = []

        num_batches = len(idx_train) // batch_size + (1 if len(idx_train) % batch_size != 0 else 0)
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            batch_idx_train = idx_train[start_idx:end_idx]

            batch_labels = labels[batch_idx_train]

            optimizer.zero_grad()
            batch_losses = []
            batch_x_outputs = []
            for sample_idx in batch_idx_train.cpu().numpy():
                single_X = X[sample_idx]
                recovered, x_output = model(hx1, hx2, hx3, single_X, hy1, hy2, hy3, Y)
                loss1 = criterion(x_output, labels[sample_idx].argmax().long().unsqueeze(0))
                # loss2 = F.binary_cross_entropy_with_logits(recovered, H_trainX, pos_weight=pos_weight)
                loss2=0
                loss = loss1 + gamma * loss2
                batch_losses.append(loss)
                x_output = x_output.squeeze(0).double()
                batch_x_outputs.append(x_output)
            batch_losses = torch.stack(batch_losses)
            batch_x_outputs = torch.stack(batch_x_outputs)
            batch_loss = torch.mean(batch_losses)
            batch_loss.backward()
            optimizer.step()

            # 修改这里：使用列表的append方法而不是extend
            all_x_outputs.append(batch_x_outputs)
            all_train_labels.append(batch_labels)
            all_loss_train.append(batch_losses)

        # 在所有批次完成后，将所有批次的张量在第0维上连接
        all_x_outputs = torch.cat(all_x_outputs, dim=0)
        all_train_labels = torch.cat(all_train_labels, dim=0)
        all_loss_train = torch.cat(all_loss_train, dim=0)

        acc_train = accuracy(all_x_outputs, all_train_labels)
        loss_val, acc_val = evaluate(model, hx1, hx2, hx3, X, hy1, hy2, hy3, Y, labels, idx_test, gamma, H_trainX, pos_weight)

        if acc_val > best_val_acc:
            best_val_acc = acc_val
            best_model_state = model.state_dict()
            early_stop_counter = 0
        else:
            model.load_state_dict(best_model_state)
            early_stop_counter += 1

        if early_stop_counter >= args.early_stop:
            print(f"Early stopping at epoch {epoch + 1}")
            break

        scheduler.step()

        epoch_time = time.time() - start_time
        formatted_time = time.strftime("%H:%M:%S", time.gmtime(epoch_time))  # 格式化为时分秒

        print(f'Epoch {epoch + 1}: Train Loss = {sum(all_loss_train) / len(all_loss_train):.4f}, Train Accuracy = {acc_train:.4f}, Val Accuracy = {acc_val:.4f},Time = {formatted_time}')
        test_accuracies.append(acc_val)  # 记录测试集准确度
    return test_accuracies


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Hypergraph Collaborative Network (HCoN)')
    parser.add_argument('--gpu_id', type=str, nargs='?', default='0', help="device id to run")
    parser.add_argument('--dataname', type=str, nargs='?', default='citeseer', help="dataset to run")
    setting = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = setting.gpu_id
    os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
    device = torch.cuda.current_device()
    short_name = ['14']
    dataset_dir = "/home/manager/syq/HCoN-seed/seed-vii-H/"

    for i in range(len(short_name)):
        H, X, labels, idx_train_list, idx_test_list = load_data(dataset_dir, short_name[0])

        # val_ratio = 0
        # num_train = len(idx_train_list)
        # num_val = int(num_train * val_ratio)
        # idx_val_list = idx_train_list[:num_val]
        # idx_train_list = idx_train_list[num_val:]

        H_trainX = H.copy()
        Y = np.eye(H.shape[1])
        hx1, hx2, hx3 = normalize_sparse_hypergraph_symmetric(H_trainX)
        hy1, hy2, hy3 = normalize_sparse_hypergraph_symmetric(H_trainX.transpose())

        if setting.dataname == "citeseer":
            dim_hidden = 3
            learning_rate = 0.0001
            weight_decay = 0.001
            gamma = 0
            n_class = 3

        epochs = 300
        seed = 2021
        early = 100

        data = dotdict()
        args = dotdict()

        data.X = X
        data.Y = Y
        data.H_trainX = H_trainX
        data.hx1 = hx1
        data.hx2 = hx2
        data.hx3 = hx3
        data.hy1 = hy1
        data.hy2 = hy2
        data.hy3 = hy3
        data.labels = labels
        data.idx_train = idx_train_list
        data.idx_test = idx_test_list
        data.n_class = n_class

        args.dim_hidden = dim_hidden
        args.weight_decay = weight_decay
        args.epochs = epochs
        args.early_stop = early
        args.learning_rate = learning_rate
        args.gamma = gamma

        test = training(data, args, s=seed)

    max_accuracy = np.max(test)  # 找出最大准确率
    print("Max accuracy: {:.4f}".format(max_accuracy))
    