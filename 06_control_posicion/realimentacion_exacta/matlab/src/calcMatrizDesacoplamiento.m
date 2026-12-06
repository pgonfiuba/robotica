function D = calcMatrizDesacoplamiento(x,f,g,h)
% Calculo de la matriz de desacoplamiento de un sistema dinámico no lineal
% descripto en VE evaluando el rango del algebra de Lie de control  
%   xp = f(x) + g(x)*u

rd = calcGradosRelativos(x,f,g,h);
clear D;
for i=1:size(h,1)
    for j=1:size(g,2)
        Lfkh = h(i); 
        for k=0:rd(i)-1 
            LgLfkh = lieDerivative(g(:,j),Lfkh,x);

            Lfkh = lieDerivative(f,Lfkh,x);
        end
        D(i,j) = LgLfkh;
    end
end
