function [y, label, U, iter, obj] = AGCILD(X,n, c, numAnchor,numNearestAnchor,bbb, beta) % ⚡新增beta参数
% Input
% B    : anchor graph (n x m)
% U0   : initial label matrix (m x c)
% beta : balance parameter for EKM energy term ⚡

% Output
% y     : label vector of n samples (n x 1)
% label : label vector of m anchors (m x 1)
% U     : label matrix of m anchors (m x c)
% iter  : number of iterations
% obj   : objective function value
m = 2^numAnchor;
data_var = mean(var(X));
alpha =bbb/ data_var;
% alpha=4;
[~, locAnchor] = AnchorGeneration(X',[1 :n],numAnchor, 1, alpha);
M=locAnchor';
B= AnchorGraphConstruction(X, M, numNearestAnchor, c);
U = initializeU(2^numAnchor, c);

%% 初始化存储
aa = sum(U, 1); % 各簇样本数 ||u_j||_1 ⚡
[~, label] = max(U, [], 2);
BBB = 2 * (B' * B);
XX = diag(BBB) / 2;

BBUU = BBB * U; 
ybby = diag(U' * BBUU / 2);

%% 计算初始目标函数值（含能量项）⚡
obj(1) = sum(sqrt(ybby)) + beta * sum(1 ./ aa); % ⚡

%% 坐标下降优化
for iter = 1:30
    for i = 1:m
        mm = label(i);
        if aa(mm) == 1
            continue; % 跳过无法移动的锚点
        end
        
        %% 计算目标函数变化
        % 原目标函数变化
        V2 = ybby' + (BBUU(i,:) + XX(i)) .* (1 - U(i,:));
        V1 = ybby' - (BBUU(i,:) - XX(i)) .* U(i,:);
        delta = sqrt(V2) - sqrt(V1); % 原目标函数差异
        
        % EKM能量项变化 ⚡
        delta_energy = zeros(1, c);
        for q = 1:c
            if q == mm
    delta_energy(q) = beta * (1/aa(q) - 1/(aa(q)-1));
         else
    delta_energy(q) = beta * (1/(aa(q)+1)  - 1/aa(q) );
         end
      end
        delta = delta + delta_energy; % 综合差异 ⚡
        
        %% 更新簇分配
        [~, q] = max(delta);
        if mm ~= q
            % 更新簇统计量
            aa(q) = aa(q) + 1;
            aa(mm) = aa(mm) - 1;
            
            % 更新ybby
            ybby(mm) = V1(mm);
            ybby(q) = V2(q);
            
            % 更新标签矩阵
            U(i, mm) = 0;
            U(i, q) = 1;
            label(i) = q;
            
            % 更新BBUU
            BBUU(:, mm) = BBUU(:, mm) - BBB(:, i);
            BBUU(:, q) = BBUU(:, q) + BBB(:, i);
        end
    end
    
    %% 计算新目标函数值（含能量项）⚡
    obj(iter+1) = sum(sqrt(ybby)) + beta * sum(1 ./ aa); 
    
    %% 收敛判断
    if iter > 1 && abs(obj(iter) - obj(iter-1)) < 1e-6
        break;
    end
end
%% 生成最终标签
F = B * U;
[~, y] = max(F, [], 2);
end