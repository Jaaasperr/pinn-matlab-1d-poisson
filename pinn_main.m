% =========================================================================
% pinn_main.m
% PINN for the 1-D Poisson BVP:
%
%   u''(x) + pi^2 sin(pi x) = 0,   x in [0,1]
%   u(0) = 0,   u(1) = 0
%   u*(x) = sin(pi x)
% =========================================================================

clear; clc; close all;

rng(42, 'twister');

fprintf('=============================================================\n');
fprintf('  PINN  —  1-D Poisson BVP  (corrected)\n');
fprintf('  u''''(x) + pi^2 sin(pi x) = 0,  u(0)=u(1)=0\n');
fprintf('=============================================================\n\n');

% 1. Hyperparameters

N_col      = 100;
maxEpochs  = 10000;
learnRate  = 1e-3;
lambda_pde = 1.0;
lambda_bc  = 10.0;
hiddenSize = 32;
numLayers  = 3;
logEvery   = 1000;

% 2. Collocation and boundary points

x_int  = linspace(0, 1, N_col + 2)';
x_int  = x_int(2:end-1);

x_col_dl = dlarray(x_int', 'CB');

x_bc_dl = dlarray([0.0, 1.0], 'CB');
u_bc_dl = dlarray([0.0, 0.0], 'CB');

x_diag    = linspace(0, 1, 50);
x_diag_dl = dlarray(x_diag, 'CB');

% 3. Build network ──────────────────────────────────────────────────────

fprintf('Building network...\n');
net = build_network(hiddenSize, numLayers);
fprintf('\n');

% 4. Adam state

trailingAvg   = [];
trailingAvgSq = [];

lossHistory = nan(maxEpochs, 3);

% 5. Training loop

fprintf('Training  (Adam, lr=%.0e, %d epochs)...\n\n', learnRate, maxEpochs);
fprintf('  %-8s  %-12s  %-12s  %-12s\n', 'Epoch', 'Total', 'PDE', 'BC');
fprintf('  %s\n', repmat('-', 1, 50));

tic;

for epoch = 1:maxEpochs

    [loss, gradients, lPDE, lBC] = dlfeval( ...
        @compute_loss, ...
        net, x_col_dl, x_bc_dl, u_bc_dl, lambda_pde, lambda_bc);

    [net, trailingAvg, trailingAvgSq] = adamupdate( ...
        net, gradients, trailingAvg, trailingAvgSq, epoch, learnRate);

    lossHistory(epoch, 1) = double(extractdata(loss));
    lossHistory(epoch, 2) = double(extractdata(lPDE));
    lossHistory(epoch, 3) = double(extractdata(lBC));

    if mod(epoch, logEvery) == 0 || epoch == 1

        fprintf('  %-8d  %-12.4e  %-12.4e  %-12.4e\n', ...
                epoch, lossHistory(epoch,1), lossHistory(epoch,2), lossHistory(epoch,3));

        u_diag = double(extractdata(predict(net, x_diag_dl)));

        u_quarter  = u_diag(13);
        u_half     = u_diag(25);
        u_threequarter = u_diag(38);

        exact_q  = sin(pi * x_diag(13));
        exact_h  = sin(pi * x_diag(25));
        exact_tq = sin(pi * x_diag(38));

        fprintf('    Diag u: [x≈0.25]=%.4f (exact %.4f) | [x=0.5]=%.4f (exact %.4f) | [x≈0.75]=%.4f (exact %.4f)\n', ...
                u_quarter,  exact_q, ...
                u_half,     exact_h, ...
                u_threequarter, exact_tq);

        if epoch >= 2000 && abs(u_half) < 0.1
            fprintf('    *** WARNING: u(0.5) still near zero at epoch %d.\n', epoch);
            fprintf('    *** Check that compute_loss.m has EnableHigherDerivatives=true\n');
            fprintf('    *** on BOTH dlgradient calls.\n');
        end

        fprintf('\n');
    end

end

elapsed = toc;
fprintf('Training complete in %.1f s\n\n', elapsed);

% 6. Evaluation on a dense grid

N_eval    = 500;
x_eval    = linspace(0, 1, N_eval)';
x_eval_dl = dlarray(x_eval', 'CB');

u_pred_dl = predict(net, x_eval_dl);
u_pred    = double(extractdata(u_pred_dl))';
u_ref     = u_exact(x_eval);
abs_err   = abs(u_pred - u_ref);

rel_l2  = norm(u_pred - u_ref) / (norm(u_ref) + 1e-14);
mae     = mean(abs_err);
max_ae  = max(abs_err);

fprintf('─── Evaluation Metrics (N = %d) ──────────────────────────\n', N_eval);
fprintf('  Relative L2 error : %.4e\n', rel_l2);
fprintf('  Mean abs error    : %.4e\n', mae);
fprintf('  Max  abs error    : %.4e\n', max_ae);
fprintf('──────────────────────────────────────────────────────────\n\n');

% 7. Save metrics

fid = fopen('metrics.txt', 'w');
fprintf(fid, 'PINN — 1-D Poisson BVP (corrected)\n');
fprintf(fid, '  Relative L2 error : %.6e\n', rel_l2);
fprintf(fid, '  Mean abs error    : %.6e\n', mae);
fprintf(fid, '  Max  abs error    : %.6e\n', max_ae);
fprintf(fid, '  Training time (s) : %.1f\n', elapsed);
fprintf(fid, '  Epochs            : %d\n',   maxEpochs);
fprintf(fid, '  Hidden layers     : %d x %d\n', numLayers, hiddenSize);
fclose(fid);
fprintf('Metrics written -> metrics.txt\n');

% 8. Save figures

fprintf('Saving figures...\n');
metrics.rel_l2 = rel_l2;
metrics.mae    = mae;
metrics.max_ae = max_ae;

save_figures(lossHistory, x_eval, u_pred, u_ref, abs_err, metrics);

fprintf('\nAll outputs in current directory.\n');
fprintf('=============================================================\n');