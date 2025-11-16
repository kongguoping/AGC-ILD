function U = initializeU(m, c)
    % m: number of anchors
    % c: number of clusters
    % U: m x c indicator matrix

    U = zeros(m, c); % Initialize U as a zero matrix
    for i = 1:m
        idx = randi(c); % Randomly select a cluster index
        U(i, idx) = 1;  % Set the corresponding element to 1
    end
end