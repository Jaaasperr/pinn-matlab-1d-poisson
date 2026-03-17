function [loss, gradients, lPDE, lBC] = compute_loss( ...
        net, xCol, xBC, uBC, lambdaPDE, lambdaBC)

    u = forward(net, xCol);

    u_x = dlgradient(sum(u, 'all'), xCol, ...
                     'EnableHigherDerivatives', true);

    u_xx = dlgradient(sum(u_x, 'all'), xCol, ...
                      'EnableHigherDerivatives', true);

    f        = pi^2 .* sin(pi .* xCol);
    residual = u_xx + f;
    lPDE     = mean(residual .^ 2, 'all');

    uBC_pred = forward(net, xBC);
    lBC      = mean((uBC_pred - uBC) .^ 2, 'all');

    loss = lambdaPDE .* lPDE + lambdaBC .* lBC;

    gradients = dlgradient(loss, net.Learnables);
end