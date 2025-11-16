function [C, F, y] = BalancedEKM_with_one_XX(X, alpha)
% X: d x n 数据矩阵
% alpha: 排斥强度参数
% 输出:
%   C: d x 2 质心矩阵
%   F: n x 2 分配矩阵（独热编码）
%   y: n x 1 簇标签（1或2）
% 修改hKM_EKM.m中的递归终止条件
[d, n] = size(X);
data = X'; % 转换为 n x d 格式

% 初始化质心
c1 = data(randi(n), :);
c2 = data(randi(n), :);

max_iter = 100;
tol = 1e-5;
 J_history = zeros(max_iter, 1);
for iter = 1:max_iter
    % 计算样本到质心的距离
    d1 = 0.5 * sum((data - c1).^2, 2); % 0.5||x - c1||^2
    d2 = 0.5 * sum((data - c2).^2, 2); % 0.5||x - c2||^2
    
    % 玻尔兹曼权重计算
    Z = exp(-alpha * [d1, d2]);
    Z_sum = sum(Z, 2);
    w1 = Z(:,1) ./ (Z_sum + eps); % 避免除以零
    w2 = Z(:,2) ./ (Z_sum + eps);
    
    % 动态排斥因子调整
    mean_d1 = mean(d1);
    mean_d2 = mean(d2);
    repulsion = exp(-alpha * abs(mean_d1 - mean_d2));
    
    % 调整权重以平衡簇大小
   
adjusted_w1 = max(w1 .* (1 + repulsion .* (d1 - (d1 + d2)/2)), eps);
adjusted_w2 = max(w2 .* (1 + repulsion .* (d2 - (d1 + d2)/2)), eps);
    % 强制平衡分配（按权重差排序）
    [~, sorted_idx] = sort(adjusted_w1 - adjusted_w2, 'ascend');
    cluster1_indices = sorted_idx(1:floor(n/2));
    cluster2_indices = sorted_idx(floor(n/2)+1:end);
    
    % 更新质心（加权平均）
   % 修改BalancedEKM_with_one_XX.m中的质心更新部分
sum_w1 = sum(adjusted_w1(cluster1_indices)) + eps;
sum_w2 = sum(adjusted_w2(cluster2_indices)) + eps;
new_c1 = (adjusted_w1(cluster1_indices)' * data(cluster1_indices, :)) / sum_w1;
new_c2 = (adjusted_w2(cluster2_indices)' * data(cluster2_indices, :)) / sum_w2;
    
    % 收敛检查
    if norm(new_c1 - c1) < tol && norm(new_c2 - c2) < tol
        break;
    end
    c1 = new_c1;
    c2 = new_c2;
end


% 输出质心（d x 2）
C = [c1', c2'];

% 生成分配矩阵和标签
F = zeros(n, 2);
F(cluster1_indices, 1) = 1;
F(cluster2_indices, 2) = 1;
[~, y] = max(F, [], 2);
end