function Z = computeZ(samples, anchors)
    % samples: n x d matrix, where n is the number of samples and d is the dimension
    % anchors: m x d matrix, where m is the number of anchors and d is the dimension

    [n_samples, d] = size(samples);
    [m_anchors, ~] = size(anchors);
    
    % Initialize Z matrix
    Z = zeros(n_samples, m_anchors);
    
    % Calculate the distance matrix between samples and anchors
    dist_matrix = pdist2(samples, anchors, 'euclidean');
    dist_matrix = squareform(dist_matrix);
    
    % Calculate gamma
    k = 5; % You can change k based on your needs
    gamma = zeros(n_samples, 1);
    for i = 1:n_samples
        [~, idx] = sort(dist_matrix(i, :));
        gamma(i) = (k/2) * dist_matrix(i, idx(k+1)) - (1/2) * sum(dist_matrix(i, idx(1:k)));
    end
    
    % Compute Z using the formula
    for i = 1:n_samples
        [~, idx] = sort(dist_matrix(i, :));
        sorted_dist = dist_matrix(i, idx);
        sum_denominator = sum((sorted_dist(k+1) - sorted_dist(1:k)));
        Z(i, idx(1:k)) = (sorted_dist(k+1) - sorted_dist(1:k)) / sum_denominator;
    end
    
    % Add regularization term
    Z = Z + gamma * eye(n_samples);
end