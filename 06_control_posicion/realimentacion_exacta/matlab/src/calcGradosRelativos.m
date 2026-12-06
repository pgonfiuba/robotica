function rd = calcGradosRelativos(x,f,g,h)
%calcularGradosRelativos calcula los grados relativos para cada salida de
%un sistema dinámico no lineal descripto en VE 
%   xp = f(x) + g(x)*u
n = length(x);
rd = zeros(1,size(h,1));
for i=1:size(h,1)
    for j=1:size(g,2)
        idx = 0; Lfkh = h(i); flagStopCounting = false;
        rd_aux = 1;
        while idx<n && ~flagStopCounting 
            LgLfkh = lieDerivative(g(:,j),Lfkh,x);
            if simplify(LgLfkh==0) 
                rd_aux = rd_aux+1;
            else
                flagStopCounting = true;
            end
            Lfkh = lieDerivative(f,Lfkh,x);
            idx = idx+1;
        end
        if j==1 
            rd(i) = rd_aux;
        elseif rd_aux<rd(i)
            rd(i) = rd_aux;            
        end
    end
end
