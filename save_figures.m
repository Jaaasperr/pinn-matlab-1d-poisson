function save_figures(lossHistory, x_eval, u_pred, u_ref, abs_err, metrics)
% SAVE_FIGURES Generate and save the output figures.

    nEpochs = size(lossHistory, 1);
    epochs  = (1:nEpochs)';

    fig1 = figure('Visible', 'off', 'Position', [100 100 800 450]);

    semilogy(epochs, lossHistory(:,1), 'b-',  'LineWidth', 1.8, ...
             'DisplayName', 'Total loss');
    hold on;
    semilogy(epochs, lossHistory(:,2), 'r--', 'LineWidth', 1.4, ...
             'DisplayName', 'PDE loss (unweighted)');
    semilogy(epochs, lossHistory(:,3), 'g:',  'LineWidth', 1.4, ...
             'DisplayName', 'BC loss  (unweighted)');

    xlabel('Epoch',           'FontSize', 12);
    ylabel('Loss (log scale)', 'FontSize', 12);
    title('PINN Training Loss — 1-D Poisson BVP', ...
          'FontSize', 13, 'FontWeight', 'bold');
    legend('Location', 'northeast', 'FontSize', 10);
    grid on;
    set(gca, 'FontSize', 10);

    exportgraphics(fig1, 'loss_curve.png', 'Resolution', 150);
    close(fig1);
    fprintf('  Saved -> loss_curve.png\n');

    fig2 = figure('Visible', 'off', 'Position', [100 100 700 430]);

    plot(x_eval, u_ref,  'b-',  'LineWidth', 2.5, ...
         'DisplayName', 'Exact  u*(x) = sin(\pi x)');
    hold on;
    plot(x_eval, u_pred, 'r--', 'LineWidth', 1.8, ...
         'DisplayName', 'PINN  u_\theta(x)');

    xlabel('x',    'FontSize', 12);
    ylabel('u(x)', 'FontSize', 12);
    title('Solution Comparison: PINN vs Exact', ...
          'FontSize', 13, 'FontWeight', 'bold');
    legend('Location', 'north', 'FontSize', 11);
    xlim([0, 1]);
    grid on;
    set(gca, 'FontSize', 10);

    ann = sprintf('Rel L2: %.2e\nMAE: %.2e\nMax AE: %.2e', ...
                  metrics.rel_l2, metrics.mae, metrics.max_ae);
    text(0.02, 0.13, ann, 'Units', 'normalized', 'FontSize', 9, ...
         'BackgroundColor', [1 1 1 0.8], 'EdgeColor', [0.6 0.6 0.6]);

    exportgraphics(fig2, 'solution_comparison.png', 'Resolution', 150);
    close(fig2);
    fprintf('  Saved -> solution_comparison.png\n');

    fig3 = figure('Visible', 'off', 'Position', [100 100 700 390]);

    plot(x_eval, abs_err, 'k-', 'LineWidth', 1.8, 'DisplayName', '|error|');
    hold on;
    plot([0 1], [0 0], 'ro', 'MarkerSize', 9, 'LineWidth', 1.5, ...
         'DisplayName', 'BC points (u = 0 enforced)');

    xlabel('x', 'FontSize', 12);
    ylabel('|u_\theta(x) - u*(x)|', 'FontSize', 12);
    title('Absolute Pointwise Error', ...
          'FontSize', 13, 'FontWeight', 'bold');
    legend({'|error|', 'BC points'}, 'Location', 'north', 'FontSize', 10);
    xlim([0, 1]);
    ylim([0, max(abs_err) * 1.2 + 1e-8]);
    grid on;
    set(gca, 'FontSize', 10);

    exportgraphics(fig3, 'absolute_error.png', 'Resolution', 150);
    close(fig3);
    fprintf('  Saved -> absolute_error.png\n');
end