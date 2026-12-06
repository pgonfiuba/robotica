%% Prueba de un péndulo simple con articulación elásticas
% Linealizado en forma exacta y controlado por torque computado
% Este ejercicio se corresponde al ejemplo del libro de Spong 10.3.4
% El vector de estado es
% x = [posicion_eje;velocidad_eje;posicion_motor;velocidad_motor]
% Suponemos que podemos medir todas esas variables y se realiza una
% linealización exacta.

close all
clear all

%% Reemplazo con valores para hacer la simulación
m = 1;
l = 0.5;
k_e = 50;
% Sin asumir ninguna forma del eslabón en particular, tomo un dato
% cualquier para simular
J_e = m*l^2/2;
J_m = J_e/5;

param = [J_e k_e J_m  m*9.8*l];


%% Corriendo generador de trayectorias suaves. Necesito curvas con derivada
% cuarta 
inter_joint_S_profile;

%% Calculo del control
% Diseño la respuesta del lazo ubicando polos. Como es un sistema de cuarto
% orden debo especificar 4 polos.
s=zpk([],[-50 -50 -200 -200],1);
[num,den]=tfdata(s);
dd = den{1};

% Obtengo el vector de ganancias que se aplica a y-y_deseado, donde y es el
% vector transformado de estados
K_gain = flip(dd(2:end)); 

% Posiciones inicial del robot, deseadas de los ejes
X_ini = [0;0;0;0];

% Parametros de la simulación
Tfin = sim_theta(end,1);


% Ejecución de la simulación
simOut = sim('banco_pendulo_elastico','SimulationMode','normal');
theta_eje = simOut.get('q1'); 
theta_eje_p = simOut.get('q1p'); 
theta_mot = simOut.get('q2'); 
theta_mot_p = simOut.get('q2p'); 
torque = simOut.get('torque'); 

%% Figuras
figure()
subplot(2,1,1)
plot(theta_eje(:,1),theta_eje(:,2:end),'LineWidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Posición Eje [rad]');
legend('Deseado','Obtenido','Comparación Lineal','Location','southeast');
grid on;
subplot(2,1,2)
plot(theta_eje(:,1),theta_eje(:,2)-theta_eje(:,3),'LineWidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Error de seguimiento [rad]');
grid on;

figure()
plot(theta_eje(:,1),theta_eje(:,3),theta_mot(:,1),theta_mot(:,2),'LineWidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Posiciones [rad]');
legend('Eje','Motor');
grid on;

figure()
plot(theta_eje_p(:,1),theta_eje_p(:,2),theta_mot_p(:,1),theta_mot_p(:,2),'Linewidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Velocidades [rad/s]');
legend('Eje','Motor');
grid on;

figure()
plot(torque(:,1),torque(:,2),'Linewidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Torque motor [Nm]');
grid on;
