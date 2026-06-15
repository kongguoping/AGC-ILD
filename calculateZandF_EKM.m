function B=calculateZandF_EKM(X, U, k, ~)
    % X: n x d matrix of n samples with d dimensions
    % U: m x d matrix of m anchors with d dimensions
    % k: number of nearest anchors to consider for each sample
    % num_clusters: number of clusters for spectral clustering

    [n, ~] = size(X);
    m = size(U, 1);
    % 确保k不超过锚点数量m
    k = min(k, m);
    % Step 1: Calculate the similarity matrix Z with density adaptation
    Z = zeros(n, m);
    for i = 1:n
        % Calculate squared Euclidean distances
        distances = sum((X(i, :) - U).^2, 2);

        % Sort distances and get k nearest distances
        [sortedDistances, ~] = sort(distances);

        % 计算密度权重，此时k已确保不超过m
        density_weight = mean(sortedDistances(1:k)) + eps; 

        % 应用基于密度的距离调整
        adjusted_distances = distances / density_weight;

        % 排序调整后的距离并获取索引
        [adjustedSorted, adjustedIndices] = sort(adjusted_distances);

        % 计算自适应k'，不超过m
        adaptive_k = min(k + floor(density_weight/mean(sortedDistances)), m);

        % 确保valid_k不超过m
        valid_k = min(adaptive_k, m);

        % 处理valid_k等于m的情况，防止h_adaptive越界
        if valid_k == m
            h_adaptive = adjustedSorted(end) + eps; % 使用最后一个元素的值加微小量
        else
            h_adaptive = adjustedSorted(valid_k + 1);
        end

        % 计算权重
        valid_anchors = adjustedSorted(1:valid_k);
        denominator = sum(h_adaptive - valid_anchors);

        if denominator <= 0
            Z(i, adjustedIndices(1:valid_k)) = 1/valid_k;
        else
            Z(i, adjustedIndices(1:valid_k)) = (h_adaptive - valid_anchors)/denominator;
        end
    end
% Dis = EuDist2(M, M);
% [~, idx] = sort(Dis, 2);
% % 保留K'个最近邻
% newIdx = idx(:, 1:10*numNearestAnchor);
% %K'-Nearest
% Z = myConstructA_NP(X,M,numNearestAnchor,newIdx,flag);
    % 
    % B=Z;
     % 方法1
   % % Step 2: Calculate balanced diagonal matrix Delta
   %  cluster_weights = sum(Z, 1);
   %  % % Apply cluster balance regularization
   %  balance_factor = 1./(sqrt(cluster_weights) + eps);
   %  Delta = diag(cluster_weights .* balance_factor);
   %  % Step 3: Calculate normalized matrix B
   %  DeltaInv = diag(1./(diag(Delta) + eps));
   %  B = Z * sqrt(DeltaInv);
 %% 方法2
% cluster_weights = sum(Z, 1);
% balance_factor = 1./(sqrt(cluster_weights) + eps);
% Delta = diag(cluster_weights .* balance_factor);
% diag_Delta = diag(Delta);
% DeltaInv_half = diag(1./(sqrt(diag_Delta) + eps));
% B = Z * DeltaInv_half;
cluster_weights = sum(Z, 1);   % q_j
rho = 1;  % 可替换为 0, 1，1/2,  1/4, 1/6,
DeltaInv_rho = diag(1 ./ ((cluster_weights + eps).^rho));
B = Z * DeltaInv_rho;
row_sum = sum(B,2);
B = B ./ (row_sum + eps);
% 检查是否满足行归一化
row_check = sum(B, 2);
fprintf('Max row-sum error: %.12e\n', max(abs(row_check - 1)));
    %% 方法3: 对称归一化
% D_col = diag(1./(sqrt(sum(Z, 1)) + eps));
% D_row = diag(1./(sqrt(sum(Z, 2)) + eps));
% B = D_row * Z * D_col;
% 
end