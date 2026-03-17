function net = build_network(hiddenSize, numLayers)
% BUILD_NETWORK  Construct the PINN as a dlnetwork.

    if nargin < 1 || isempty(hiddenSize), hiddenSize = 32; end
    if nargin < 2 || isempty(numLayers),  numLayers  = 3;  end

    % Build layer array dynamically
    layers = featureInputLayer(1, 'Name', 'input');

    for k = 1:numLayers
        fcName  = sprintf('fc%d',   k);
        actName = sprintf('tanh%d', k);
        layers  = [layers; ...
                   fullyConnectedLayer(hiddenSize, 'Name', fcName); ...
                   TanhLayer(actName)]; %#ok<AGROW>
    end

    layers = [layers; fullyConnectedLayer(1, 'Name', 'output')];

    net = dlnetwork(layers);

    % Report parameter count
    nParams = sum(cellfun(@numel, net.Learnables.Value));
    fprintf('  Network: 1 -> [%d x tanh]^%d -> 1  |  %d parameters\n', ...
            hiddenSize, numLayers, nParams);
end
