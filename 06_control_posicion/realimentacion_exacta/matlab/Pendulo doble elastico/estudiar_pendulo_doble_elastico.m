close all; clear all


%% Modelado del sistema
% Agrego el path para las funciones de análisis de sistemas no-lineales
addpath('../src')
DP_SymbolicElasticModel;

%% Estudio del doble péndulo con juntas elásticas
% Mecanismo compuesto por dos eslabones actuado por sendos motores a través
% de juntas elásticas, desestimando efectos de disipación 
           
% Llevo el modelo en VE a la forma xp = f(x) + g(x)*u
% Obtengo los campos vectoriales f,g
g = jacobian(xp,u);
f = simplify(xp-g*u);

%% Testeamos primero si el sistema es controlable
% ESTO TARDA MUCHO
% if testControlabilidad(x,f,g)==false
%     fprintf("El sistema no es controlable\n")
%     return
% else
%     fprintf("El sistema es controlable\n")
% end

%% Testeamos luego si el sistema el linealizable
% TIENE UN ERROR EN EL CODIGO CUANDO ES MIMO
% if testLinealizable(x,f,g)==false
%     fprintf("No es posible realizar la linealización exacta del sistema\n")
%     return
% else
%     fprintf("El sistema es linealizable\n")
% end

%% Propongo un cambio de variables para la linealización
% Propongo el cambio de variables 
z = sym('z',[n,1],'real');
% La idea es armar z como la posición de los eslabones hasta su tercer
% derivada, quedando 
% z = [q q_p q_2p q_3p] 
T = [x(1:2);xp(1:2);xp(3:4);jacobian(xp(3:4),x)*xp];

%% Calculo el grado relativo tomando como salida a T(1:2)
fprintf('Calculando el grado relativo del sistema ... ');
h = T(1:2);
%h = x(5:6); % Variables motor
rd = calcGradosRelativos(x,f,g,h);
fprintf('OK\n');
fprintf('El grado relativo del sistema es r=%d\n',sum(rd));

%% Invertibilidad para la salida propuesta
% Significa determinar si tengo suficientes canales de salida como para ver
% los estados y las entradas. Así luego puedo calcular las entradas en
% función de la salida deseada
% Si el grado relativo del sistema para la salida propuesta es igual a la
% dimensión del espacio de estado entonces lo puedo llevar a la forma
% normal
if sum(rd)~=n
    fprintf('El sistema es NO invertible\n');
    return
else
    fprintf('El sistema es invertible\n');
end

%% Armo la matriz de desacoplamiento
fprintf('Armando matriz de desacoplamiento ... ');
D = calcMatrizDesacoplamiento(x,f,g,h);
fprintf('OK\n');

fprintf('El rango de la matriz de desacoplamiento es %d\n',rank(D));
if rank(D)==N_axis
    fprintf('La matriz de desacoplamiento es invertible\n');
else
    fprintf('La matriz de desacoplamiento NO es invertible\n');
end

%% Planteo del lazo interno
% Nueva Entrada de Control

fprintf('Resolviendo lazo interno ... ');
v = sym('v',[N_axis,1],'real');
bd = sym('bd',[N_axis,1],'real');
for i=1:N_axis
    l_aux = T(i);
    for r=1:rd(i)
        l_aux = lieDerivative(f,l_aux,x);
    end
    bd(i) = l_aux;
end
u = D \ (v-bd);

%u = lieDerivativeN(f,T(1),x,4)
fprintf('OK\n');

%% Calculo el modelo lineal equivalente
fprintf('Calculando modelo lineal equivalente ... ');
Aeq = zeros(n);
Beq = zeros(n,N_axis);
Ceq = zeros(N_axis,n);
Deq = zeros(N_axis,N_axis);
for i=1:N_axis
    Aeq(4*(i-1)+(2:4)-1,4*(i-1)+(2:4)) = eye(3);
    Beq(i*4,i)=1;
    Ceq(i,(i-1)*4+1)=1;
end
fprintf('OK\n');


%% Salvo el workspace para usar en el ensayo
fprintf('Salvando workspace ... ');
save([model_name '.mat'])
fprintf('OK\n');

%% Escribe la S-Function para simular
fprintf('Generando S-Function para simulación ... ');
Sfunction_name = sprintf('auto_sf_%s',model_name); 
file_name=sprintf('%s.m',Sfunction_name);
fileID = fopen(file_name,'w');
fprintf(fileID,'%% Modelo dinámico autogenerado para simulación en simulink\n');
fprintf(fileID,'%% NO EDITAR DIRECTAMENTE ESTE ARCHIVO\n');
fprintf(fileID,'%% NOTA IMPORTANTE: las variables numéricas deben estar reemplazadas en el modelo simbólico por sus valores\n\n');
fprintf(fileID,'function [sys,x0,str,ts,simStateCompliance] = %s(t,x,u,flag,X_ini)\n',Sfunction_name);
fprintf(fileID,'switch flag,\n\tcase 0,\n\t\t[sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes(X_ini);\n\tcase 1,\n\t\tsys=mdlDerivatives(t,x,u);\n\tcase 2,\n\n\tcase 3,\n\t\tsys=mdlOutputs(t,x,u);\n\tcase 9,\n\t\tsys = [];\nend\n\n');
fprintf(fileID,'function [sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes(X_ini)\n');
fprintf(fileID,'sizes = simsizes;\nsizes.NumContStates  = %d;\nsizes.NumDiscStates  = 0;\nsizes.NumOutputs     = %d;\n',n,n);
fprintf(fileID,'sizes.NumInputs      = %d;\n',N_axis);
fprintf(fileID,'sizes.DirFeedthrough = 0;\nsizes.NumSampleTimes = 1;\nsys = simsizes(sizes);\n');
fprintf(fileID,'x0  = X_ini; %% Initialize states\n');
fprintf(fileID,'str = [];\nts  = [0 0];\nsimStateCompliance = "UnknownSimState";\n%% end mdlInitializeSizes\n\n');

fprintf(fileID,'function sys=mdlDerivatives(t,x,u)\n');
for i=1:size(x,1)
    fprintf(fileID,'x%d=x(%d);\n',i,i);
end
for i=1:size(u,1)
    fprintf(fileID,'u%d=u(%d);\n',i,i);
end
for i=1:size(xp,1)
    fprintf(fileID,'xp(%d,1)=%s;\n',i,xp(i));
end
fprintf(fileID,'sys = xp;\n%% end mdlDerivatives\n\n');

fprintf(fileID,'function sys=mdlOutputs(t,x,u)\n');
fprintf(fileID,'sys = x;\n%% end mdlOutputs\n\n');
fclose(fileID);
fprintf('OK\n');

%% Escribe la función de cambio de variables
fprintf('Escribiendo función de cambio de variable para simulación ... ');
function_name = 'auto_T';
file_name=sprintf('%s.m',function_name);
fileID = fopen(file_name,'w');
fprintf(fileID,'function T=%s(x) \n',function_name);
for i=1:size(x,1)
    fprintf(fileID,'x%d=x(%d);\n',i,i);
end
for i=1:size(T,1)
    fprintf(fileID,'T(%d,1)=%s;\n',i,T(i));
end
fclose(fileID);
fprintf('OK\n');

%% Escribe la función de la ley del lazo interno
fprintf('Generando ley de lazo interno para simulación ... ');
function_name = 'auto_innerLoop';
file_name=sprintf('%s.m',function_name);
fileID = fopen(file_name,'w');
fprintf(fileID,'function u=%s(x,v) \n',function_name);
for i=1:size(x,1)
    fprintf(fileID,'x%d=x(%d);\n',i,i);
end
for i=1:size(D,1)
    for j=1:size(D,2)
        fprintf(fileID,'A(%d,%d)=%s;\n',i,j,D(i,j));
    end
end
for i=1:size(bd,1)
    fprintf(fileID,'b(%d,1)=%s;\n',i,bd(i));
end
fprintf(fileID,'u=A\\(v-b);\n');
fclose(fileID);
fprintf('OK\n');
