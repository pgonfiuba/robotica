%**************************************************************************
% Copyright (C) 2020 by Pablo Gonzalez <pgonzal@gmail.com>
%
% This program is free software: you can redistribute it and/or modify
% it under the terms of the GNU General Public License as published by
% the Free Software Foundation, either version 3 of the License, or
% (at your option) any later version.
%
% This program is distributed in the hope that it will be useful,
% but WITHOUT ANY WARRANTY; without even the implied warranty of
% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
% GNU General Public License for more details.
%
% You should have received a copy of the GNU General Public License
% along with this program.  If not, see <http://www.gnu.org/licenses/>.
%**************************************************************************
%
% Lie Derivative
%
% Usage:
% Lfg = lieDerivativeN(f,g,x,n)
%
% Input:
% f = symbolic vector field of length n (first operand)
% g = symbolic vector field of length r (second operand)
% x = symbolic vector of variables
% n = derivative order
%
% Output:
% Lfg = Lie derivative of a vector field g projected on f
%
%
% Note: define the symbolic variables as 
%       x1 =sym(x1,'real')
%       in order to get rid of the conjugates
%       (only if they are reals).
%

function LfgN = lieDerivativeN(f,g,x,N)
LfgN = g;
for i=1:N
    LfgN = lieDerivative(f,LfgN,x);
end

