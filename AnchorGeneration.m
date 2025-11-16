function [ys, centers] = AnchorGeneration(X, idx0, k, count, alpha)
% X: d x n 数据矩阵（d维特征，n个样本）
% idx0: 当前处理样本的索引
% k: 目标聚类数（2^k）
% count: 标签计数基准值
% alpha: EKM排斥强度参数
% 输出:
%   ys: 样本的簇标签
%   centers: 各层聚类中心

% n = size(X, 2);
X0 = X(:, idx0);

% 调用平衡EKM分割函数
[centers, F, y] = BalancedEKM_with_one_XX(X0, alpha);

% 生成层次标签（兼容原逻辑）
ys = 2 * count + 1 - y;
ys = sum(unique(ys)) - ys; % 确保标签唯一性

% 递归分割
if k > 1
    % 分割第一子簇
    id1 = find(y == 1);
    idx1 = idx0(id1);
    [ys1, centers1] = AnchorGeneration(X, idx1, k-1, 2*count-1, alpha);
    
    % 分割第二子簇
    id2 = find(y == 2);
    idx2 = idx0(id2);
    [ys2, centers2] = AnchorGeneration(X, idx2, k-1, 2*count, alpha);
    
    % 合并结果
    ys(id1) = ys1;
    ys(id2) = ys2;
    centers = [centers1, centers2];
end
end