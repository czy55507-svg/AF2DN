import numpy as np
import matplotlib.pyplot as plt
import scipy
from scipy.io import loadmat
from sklearn.decomposition import PCA

from thop import profile, clever_format
import auxil
from model import FDTN
from utils import train_epoch, valid_epoch, data_load, FocalLoss, predict
from sklearn.preprocessing import StandardScaler
import torch
import time
import os

os.environ["CUDA_VISIBLE_DEVICES"] = str('0')  # 指定显卡位置


def main(patchsize, epoches, encoder_dim, head_number, num_heads,  window_size, window_size_fm, mlp_ratio,  drop_path, reduction, type):

    # 导入数据
    # houston13数据集
    hsi = loadmat('datasets/houston2013/HoustonU_hsi.mat')['hsi']  # (349,1905,144)
    lidar = loadmat('datasets/houston2013/HoustonU_lidar.mat')['lidar'][:, :, None]  # (349,1905)
    gt = loadmat('datasets/houston2013/HoustonU_gt.mat')['img_gt']  # (349,1905)
    # augsburg数据集
    # hsi = loadmat('datasets/augsburg/Augsburg_hsi.mat')['hsi']
    # lidar = loadmat('datasets/augsburg/Augsburg_lidar.mat')['lidar'][:, :, None]
    # gt = loadmat('datasets/augsburg/Augsburg_gt.mat')['img_gt']
    # GRSS07数据集
    # hsi = loadmat('datasets/GRSS07_SAR_MS/GRSS07_SAR_MS.mat')['HSI_data']
    # lidar = loadmat('datasets/GRSS07_SAR_MS/GRSS07_SAR_MS.mat')['SAR_data'][:, :, None]
    # gt = loadmat('datasets/GRSS07_SAR_MS/GRSS07_SAR_MS.mat')['ground']

    # 打印数据形状以确认
    print("HSI shape:", hsi.shape)  # 应输出 (349, 1905, 144)

    hsi = hsi.astype(np.float32)
    lidar = lidar.astype(np.float32)
    gt = gt.astype(np.int8)

    height1, width1, band1 = hsi.shape
    height2, width2, band2 = lidar.shape

    print('Hyperspectral data size: ', hsi.shape)  # 打印HSI数据大小
    print('Lidar data size: ', lidar.shape)  # 打印Lidar数据大小

    # PCA降维
    dimension = 20 # 指定HSI维度
    newX = np.reshape(hsi, (-1, hsi.shape[2]))
    pca = PCA(n_components=dimension, whiten=True)
    newX = pca.fit_transform(newX)
    hsi = np.reshape(newX, (hsi.shape[0], hsi.shape[1], dimension))

    # 数据合并和标准化
    data = np.concatenate([hsi, lidar], axis=2)  # HSI与Lidar数据叠加
    [m1, n1, l1] = np.shape(data)
    data = data.reshape(m1 * n1, l1)
    data = StandardScaler().fit_transform(data)  # 标准化
    data = data.reshape(m1, n1, l1)

    num_classes = len(np.unique(gt)) - 1  # number of classes
    # 数据加载
    train_loader, test_loader, val_loader, total_pos_test = data_load(data, gt, patchsize, val_percent=0.15, use_val=True)  # 筛选训练集、验证集和测试集

    # -------------------------------------------------------------------------------
    # 模型创建
    model = FDTN(num_classes, patchsize, encoder_dim,head_number, num_heads,  window_size, window_size_fm,  mlp_ratio, drop_path, reduction, type,c1=dimension, c2=band2).cuda()

    # for inputs, _ in train_loader:
    #     inputs = inputs.cuda()
    #     break
    # # # 计算 FLOPs 和参数数量
    # flops, params = profile(model, inputs=(inputs,))
    # # 格式化输出
    # flops_str, params_str = clever_format([flops, params], "%.3f")
    # print(f'FLOPs (formatted): {flops_str}')
    # print(f'Parameter count (formatted): {params_str}')

    # 损失函数： 使用交叉熵损失函数 (CrossEntropyLoss) 来进行分类
    criterion = torch.nn.CrossEntropyLoss()
    # 优化器： 使用 Adam 优化器来更新模型参数，学习率为 1e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    # 学习率调度器： 每训练 5 个 epoch 学习率衰减 0.9
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epoches // 5, gamma=0.9)

    best_acc = -1
    print("start training")
    tic1 = time.time()
    train_losses = []
    train_acces = []
    # 用数组保存每一轮迭代中，在测试数据上测试的损失值和精度值，为了通过画图展示出来
    eval_losses = []
    eval_acces = []

    # 训练和验证
    for epoch in range(epoches):
        # train model
        model.train()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
        train_losses.append(train_loss)
        train_acces.append(train_acc)

        scheduler.step()
        eval_loss, eval_acc = valid_epoch(model, val_loader, criterion)
        eval_losses.append(eval_loss)
        eval_acces.append(eval_acc)

        print('epoch: {} | train loss: {} train acc: {} | eval loss: {} eval acc: {}'
              .format(epoch, train_loss, train_acc, eval_loss, eval_acc))

        # save model
        if eval_acc > best_acc:
            best_acc = eval_acc
            state = {
                'state_dict': model.state_dict(),
                'best_acc': best_acc,
            }
            torch.save(state, "best_model.pth.tar")


    toc1 = time.time()
    # 加载最佳模型并进行测试
    checkpoint = torch.load("best_model.pth.tar")
    best_acc = checkpoint['best_acc']
    model.load_state_dict(checkpoint['state_dict'])

    print("FINAL:      ACCURACY", best_acc)
    tr_time = toc1 - tic1
    tic2 = time.time()
    prediction = predict(test_loader, model, criterion, True)
    prediction = np.argmax(prediction, axis=1)




    # pre_v_int = prediction.astype(np.int8)
    # total_pos_TE_int = total_pos_test.astype(np.int32)
    # data_dict = {
    #     'total_pos_test': total_pos_TE_int,
    #     'prediction': pre_v_int
    # }
    # scipy.io.savemat('result_pos.mat', data_dict, format='5')
    # print("数据已保存为 result.mat")




    # 分类报告
    classification, confusion, results = auxil.reports(prediction, np.array(test_loader.dataset.__labels__()))
    toc2 = time.time()
    te_time = toc2 - tic2
    print("Final records:")

    # 输出时间
    print("Running Traing Time: {:.2f}".format(tr_time))
    print("Running Test Time: {:.2f}".format(te_time))
    print("**************************************************")
    return results[0], results[1], results[2], results[3:len(results)], tr_time, te_time


if __name__ == '__main__':
    num = 1
    OA = []
    AA = []
    KAPPA = []
    CA = []
    spatial_size = 8  # patch size
    epoches = 100  # 设置迭代次数
    encoder_dim = 64
    head_number = 8
    num_heads = 4
    window_size = 2
    window_size_fm = 4
    mlp_ratio = 8
    drop_path = 0.15
    reduction = 8
    type='W'
    Train_t = []
    Test_t = []

    # 实验循环
    for i in range(num):
        print('iteration {}'.format(i + 1))
        oa, aa, kappa, ca, tr_time, te_time = main(spatial_size, epoches, encoder_dim, head_number,num_heads,  window_size, window_size_fm, mlp_ratio,  drop_path, reduction, type)
        OA = np.hstack((OA, oa))
        AA = np.hstack((AA, aa))
        KAPPA = np.hstack((KAPPA, kappa))
        CA.append(ca)
        Train_t = np.hstack((Train_t, tr_time))
        Test_t = np.hstack((Test_t, te_time))

    # 统计结果
    OA_average = np.mean(OA)
    OA_std = np.std(OA)
    AA_average = np.mean(AA)
    AA_std = np.std(AA)
    KAPPA_average = np.mean(KAPPA)
    KAPPA_std = np.std(KAPPA)
    CA_average = np.mean(CA, axis=0)
    CA_std = np.std(CA, axis=0)
    Train_t_avg = np.mean(Train_t)
    Test_t_avg = np.mean(Test_t)

    print("OA avg: {:.4f}, AA avg: {:.4f}, Kappa avg: {:.4f}".format(OA_average, AA_average, KAPPA_average))
    print("OA std: {:.4f}, AA std: {:.4f}, Kappa std: {:.4f}".format(OA_std, AA_std, KAPPA_std))
    print("CA avg: {}".format(CA_average))
    print("CA std: {}".format(CA_std))
    print("Train_t avg: {}".format(Train_t_avg))
    print("Test_t avg: {}".format(Test_t_avg))
