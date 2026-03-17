classdef TanhLayer < nnet.layer.Layer 
% TanhLayer Element-wise hyperbolic tangent activation layer.

    methods

        function layer = TanhLayer(name)
            if nargin > 0
                layer.Name = name;
            end
            layer.Description = 'Hyperbolic tangent (tanh) activation';
        end

        function Z = forward(~, X)
            Z = tanh(X);
        end

        function Z = predict(~, X)
            Z = tanh(X);
        end

    end
end