function [flag_linealizable,Delta] = testLinealizable(x,f,g)
% Linealización exacta
%
% PRIMERO un poco de teoría
% Sean k<=n campo vectoriales f_i 
% Sea una distribución Delta = span{f_i} 1<=i<=k
% Se dice que es INVOLUTIVA si [f_i,f_j] pertenece a la distribución
% Sea la distribución DeltaP = span{f_k+1, f_n} de manera que <f_i,f_j>=0
% para todo i<=k, j>=k+1
% La distribución Delta se dice que es completamente integrable si cada
% elemento de DeltaP puede expresarse como un gradiente de un campo escalar
% La involutibilidad es más fácil de probar que la integrabilidad completa,
% salvo gracias al teorema de Frobenius que dice:
% Una distribución es completamente integrable sii es involutible
% 
% APLICACIÓN a la linealización de sistemas NL
% Hay que testear si la distribución armada con los corchetes recursivos de
% Lie hasta n-2 entre f,g son involutibles

n = length(x);
% Calculo la distribución
Lc = liebracket(f,g,x,n-1);
Delta = Lc(:,1:n-1);
% Verifico si es involutible, testeando si el corchete de Lie entre los
% componentes de la distribución, quedan en la distribución
flag_no_involutible = false;
for i=1:n-1
    for j=i+1:n-1
        Laux = liebracket(Delta(:,i),Delta(:,j),x,1);
        rr = rank([Delta Laux(:,end)]);
        if rr==n 
            flag_no_involutible = true;
        end
    end
end

flag_linealizable = ~flag_no_involutible;
