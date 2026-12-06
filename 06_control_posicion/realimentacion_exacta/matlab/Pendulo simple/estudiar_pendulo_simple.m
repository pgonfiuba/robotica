close all
clear all

if ~exist('model_name')
    addpath('../robotMF/modelizador/src')
    addpath('../src')
    load('pendulo_simple.mat')
end

%% Expresión del modelo en VE
%Variables del Modelo en VE
u = sym('u',[N_axis 1],'real');
x = [q;q_p];
x_p = sym('x_p',[N_axis 1],'real');
n = length(x);

% Lo llevo a la forma 
% x_p = f(x) + g(x)*u
f = [q_p;M^{-1}*(-C*q_p-G-Frs)];
g = [zeros(size(q_p));M^{-1}];

fprintf('Modelo en VE\n')
fprintf('f=\n')
disp(vpa(f,7))
fprintf('g=\n')
disp(vpa(g,7))


%% Pruebo controlabilidad
% Quiero ver el rango del algebra de Lie de control 
flag_controlable = testControlabilidad(x,f,g);
if flag_controlable
    fprintf('El sistema es controlable\n')
else
    fprintf('El sistema es NO controlable\n')
    return
end


%% Test de existencia de solución
[flag_linealizable,Delta] = testLinealizable(x,f,g);
if flag_linealizable
    fprintf('El sistema es linealizable\n')
else
    fprintf('El sistema NO es linealizable\n')
end

%% Asigno una salida para el sistema
fprintf('Salida propuesta\n')
h = q  % Mido solo posición

%% Prueba de observabilidad (considerando la salida propuesta)
flag_observable = testObservabilidad(x,f,h);
if flag_observable 
    fprintf('El sistema es observable desde la salida propuesta\n')
else
    fprintf('El sistema es NO observable desde la salida propuesta\n')
end

%% Calculo el grado relativo (para la salida propuesta)
rd = calcGradosRelativos(x,f,g,h);
fprintf('Vector de grados relativos rd\n')
disp(rd)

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

%% Calculo la matriz de desacoplamiento para la salida propuesta
D = calcMatrizDesacoplamiento(x,f,g,h);

fprintf('Matriz de desacoplamiento D:\n');
disp(D)
fprintf('Rango matriz de desacoplamiento= %d\n',rank(D));
if rank(D)==size(h,1)
    fprintf('El sistema tiene un grado relativo r=%d\n',sum(rd))
end

%% Calculo la linealización exacta
T = sym('T',[n,1],'real');
dT1 = sym('dT1',[n,1],'real');

% Como la h(x):=q1 nos da un sistema de r==n
% entonces T(1) = q1 es solución de las ecs diferenciales
T(1) = h;
% Calculo el resto de los cambios de variables
for i=2:n
    T(i) = gradient(T(i-1),x)' * f;
end

% Nueva Entrada de Control
v = sym('v','real');
u = 1/(gradient(T(n),x)' * g) * (v- (gradient(T(n),x)' * f));

% Muestro resultados
fprintf('Ley del lazo interno (realimentación no lineal\n');
disp(vpa(u,7))

fprintf('Comprobación del sistema resultante con la realimentación no lineal\n');
disp(f+g*u)
