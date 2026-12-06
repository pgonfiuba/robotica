function flag_observable = testObservabilidad(x,f,h)
%testObservabilidad prueba la observabilidad de un sistema dinámico no
%lineal descripto en VE evaluando el rango del espacio de observación
%   xp = f(x) + g(x)*u

flag_observable = false;
n = length(x);
O = h;
for i=1:n-1
    O = [O lieDerivative(f,O(i),x)];
end
O = reshape(O,1,size(O,1)*size(O,2));
dO = jacobian(O,x)';
if rank(dO)==n
    flag_observable = true;
end

