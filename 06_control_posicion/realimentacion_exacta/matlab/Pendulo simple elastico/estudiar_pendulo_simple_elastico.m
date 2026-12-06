close all

% Agrego el path para las funciones de análisis de sistemas no-lineales
addpath('../src')

%% Ejemplo 10.3.4 Spong

% Mecanismo compuesto por un único eslabón actuado por un motor (J) a través de
% una junta elástica (k), desestimando efectos de disipación

clear all

% Variables de estado y sus derivadas
q = sym('q',[2 1],'real');
qp = sym('qp',[2 1],'real');
q2p = sym('q2p',[2 1],'real');
% Entrada
u = sym('u','real');

% Parámetros del modelo
I = sym('I','real');
J = sym('J','real');
k = sym('k','real');
MgL = sym('MgL','real');

% Modelo en VE de la planta
q2p(1) = -1/I * (MgL * sin(q(1)) + k*(q(1)-q(2)) );
q2p(2) = 1/J * ( k*(q(1)-q(2))  + u);

% Cambio de variables
x = sym('x',[4 1],'real');
xp = sym('x',[4 1],'real');
n = size(x,1);

xp(1) = x(2);
xp(2) = subs(q2p(1),  [q(1)     q(2)    ], ...
                      [x(1)     x(3)    ]);
xp(3) = x(4);
xp(4) = subs(q2p(2),  [q(1)     q(2)    ], ...
                      [x(1)     x(3)    ]);
            

% Obtengo los campos vectoriales f,g
g = diff(xp,u);
f = simplify(xp-g*u);

fprintf('Modelo en VE\n')
fprintf('f=\n')
disp(vpa(f,7))
fprintf('g=\n')
disp(vpa(g,7))

%% Testeamos primero si el sistema es controlable
if testControlabilidad(x,f,g)==false
    fprintf("El sistema no es controlable\n")
    return
else
    fprintf("El sistema es controlable\n")
end

%% Testeamos luego si el sistema el linealizable
if testLinealizable(x,f,g)==false
    fprintf("No es posible realizar la linealización exacta del sistema\n")
    return
else
    fprintf("El sistema es linealizable\n")
end

%% Obtengo la transformación que me permite llegar a la forma normal
% Armo la matriz con los corchetes de Lie
% Este es el espacio que se puede describir con la distribución Delta
ad_fng = liebracket(f,g,x,n-1);

% Obtengo el conjunto de ecs. diferenciales para T1
T = sym('T',[n,1],'real');
dT1 = sym('dT1',[n,1],'real');

% Resuelvo el sistema de ecs diferenciales para dT1/dx1
dT1_sn = solve(dT1' * ad_fng-[0 0 0 1],dT1);
T(1) = dT1_sn.dT11 * x(1)+dT1_sn.dT12 * x(2)+dT1_sn.dT13 * x(3)+dT1_sn.dT14 * x(4);
% Calculo el resto de los cambios de variables
for i=2:n
    T(i) = gradient(T(i-1),x)' * f;
end

%% Otra para T 
% En vez de hallar T(1) como Sn. de un sistema de ecs. diferenciales,
% propongo una función candidata para ella y veo si puedo llegar a la forma
% normal  
T(1) = x(1); %-> La salida es la posición del eje 
%T(1) = x(2); %-> La salida es la posición del eje motor
% Calculo el resto de los cambios de variables
for i=2:n
    T(i) = gradient(T(i-1),x)' * f;
end

% Muestro resultados
fprintf('Función de cambio de VE\n');
disp(T)

%% Calculo el grado relativo tomando como salida a T(1)
h = T(1);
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

%% Calculo la realimentación para linealización exacta
% Nueva Entrada de Control
v = sym('v','real');
u = 1/(gradient(T(n),x)' * g) * (v- (gradient(T(n),x)' * f));

% Muestro resultados
fprintf('Ley del lazo interno (realimentación no lineal\n');
disp(u)

%% Chequeo la linealización exacta
%a = ((k + MgL*cos(x(1)))*(k*(x(1) - x(3)) + MgL*sin(x(1))))/I^2 + (MgL*x2^2*sin(x(1)))/I + (k^2*(x(1) - x(3)))/(I*J)

% zp = simplify(jacobian(T,x)*(f+g*u));
% 
% z=sym('z',[4,1],'real');
% zp_z = subs(zp,[x(1) x(2) x(3) x(4)],[z(1) z(2) z(1)+I/k*(z(3)+MgL/I*sin(z(1)))  z(2)+I/k*(z(4)+MgL/I*cos(z(1))*z(2))])
% zp_z = simplify(zp_z);
% aas=vpa(simplify(subs(aas,[MgL I J k],[m*9.8*l J_e J_m k_e])));
% 
% 
% simplify(subs(T,[x(1) x(2) x(3) x(4)],[z(1) z(2) z(1)+I/k*(z(3)+MgL/I*sin(z(1)))  z(2)+I/k*(z(4)+MgL/I*cos(z(1))*z(2))]))
