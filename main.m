clear;
clc
folder_now = pwd;
addpath([folder_now, '\fun']);
addpath([folder_now, '\data']);
dataname=["MSRA25_uni"];
%% ==================== Load Datatset and Normalization ===================
for it_name = 1:length(dataname)
    load(strcat('data/',dataname(it_name),'.mat'));
  gt=Y;  
X=NormalizeData(X);
 cls_num=length(unique(gt));
[n,~] = size(gt);
    %% ========================== Parameters Setting ==========================
    %% 2. 设置算法参数
params = struct();
params.max_iter = 100;
params.tol = 1e-6;
params.mu = 1e-5;
params.lambda = 5;
params.p = 0.8;
params.mu_increase_rate = 1.2;
params.mu_max = 10;
    result=[];
    num = 0;
    max_val=0;
    record_num = 0;
    ii=0;
    current_iteration = 0;
    numNearestAnchor_range =5:1:8;
    beta_range = -2:1:2;
    anchor_range = 5:1:10;
    bbb_range= 2:1:10;
       total_iterations = length(numNearestAnchor_range) * length(beta_range) *length(bbb_range) * length(anchor_range);
    fprintf('开始实验 %s，总共需要运行 %d 次参数组合\n', dataname(it_name), total_iterations);
    %% ============================ Optimization ==============================
    for i_numNearestAnchor = 5:1:8
            for i_beta = -2:1:2
                    for i_anchor = 5:1:10
                        for i_bbb=2:1:10
                        numNearestAnchor = i_numNearestAnchor;
                        beta = 10^(i_beta);
                        anc = i_anchor;
                        bbb=i_bbb;
                        ii=ii+1;
                        tic;
                         current_iteration = current_iteration + 1;
                        % 显示进度
                        progress_percent = round((current_iteration / total_iterations) * 100, 1);
                       fprintf('进度: %d/%d (剩余%d次) - 参数: bbb=%d, beta=10^%d, anchor=%d\n', ...
        current_iteration, total_iterations, total_iterations - current_iteration, ...
        i_numNearestAnchor, i_beta, anc);
                       t_start = tic;

                     [y, label, U, iter, obj] = AGCILD(X,n, cls_num, anc, numNearestAnchor,i_bbb, beta);
                        time = toc;
                        [result(ii,:)]=  ClusteringMeasure(gt,y);
                        if result(ii,1) > max_val
                            max_val = result(ii,1);
                            record = [numNearestAnchor,beta,anc,bbb,time];
                            record_result = result(ii,:);
                            % record_c ={FF,Z,B,converge_Z,converge_Z_G};
                            record_time = time;
                        end
                        end
                    end
              end
    end
    disp('The best result of '+dataname(it_name))
    record_result
    save('.\result_ours\result_ours_'+dataname(it_name),'result','record','max_val','record_result','time')
end
% save result_ours\result_ours_CCV0.3964  ;
