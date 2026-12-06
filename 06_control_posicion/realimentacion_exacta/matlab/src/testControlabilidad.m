function flag_controlable = testControlabilidad(x,f,g)
%TESTCONTROLABILIDAD prueba la controlabilidad de un sistema dinámico no
%lineal descripto en VE evaluando el rango del algebra de Lie de control 
%   xp = f(x) + g(x)*u

flag_controlable = false;
n = length(x);
Lc = [];
for j=1:size(g,2)
    Lc = [Lc liebracket(f,g(:,j),x,n-1)];
end
if rank(Lc)==n
    flag_controlable = true;
end
end

