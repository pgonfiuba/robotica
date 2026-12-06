%% Prueba de un péndulo doble con articulación elásticas
% Linealizado en forma exacta y controlado por torque computado
% El vector de estado es
% x = [posicion_ejes;velocidad_ejes;posicion_motores;velocidad_motores]
% Suponemos que podemos medir todas esas variables y se realiza una
% linealización exacta.

close all; clear all
load('dp.mat')

%% Corriendo generador de trayectorias suaves. Necesito curvas con derivada
% cuarta 
sim_theta = inter_joint_S_profile([0 -45 45 45; 0 -90 0 0],[1 1 0.5]);


%% Calculo del control
% Diseño la respuesta del lazo ubicando polos. Como es un sistema de
% segundo orden debo especificar 2 polos.
s=zpk([],[-30 -30],1);
[num,den]=tfdata(s);
dd = den{1};

% Obtengo el vector de ganancias que se aplica a z-z_deseado, donde z es el
% vector transformado de estados
K_gain = zeros(N_axis,n);
K_gain(1,1:2:end) = flip(dd(2:end));
K_gain(2,2:2:end) = flip(dd(2:end));

%% Simulación
% Posiciones inicial del robot, deseadas de los ejes
X_ini = zeros(n,1);

% Parametros de la simulación
Tfin = sim_theta(end,1);

% Ejecución de la simulación
simOut = sim('banco_doble_pendulo','SimulationMode','normal');
sim_q = simOut.get('q'); 
sim_qp = simOut.get('qp'); 
torque = simOut.get('torque'); 

%% Cálculo de la trayectoria
POS = [];
POS_d = [];
for i=1:size(sim_q,1)
    A_aux = auto_dirKinematics_dp(sim_q(i,4:5));
    POS(i,1:2) = A_aux(1:2,4)'*1000;
    A_aux = auto_dirKinematics_dp(sim_q(i,2:3));
    POS_d(i,1:2) = A_aux(1:2,4)'*1000;
end
POS_err = sqrt(sum((POS-POS_d)'.^2));

%%
figure();
plot(sim_q(:,1),sim_q(:,2:3),'Linewidth',2)
legend('Eje 1','Eje 2')
title(['Posición Eje' num2str(i)])
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Posición [rad]');
grid on;

%%
figure();
plot(sim_qp(:,1),sim_qp(:,2:end),'Linewidth',2)
legend('Eje 1','Eje 2')
title(['Velocidad Eje' num2str(i)])
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Velocidad [rad/s]');
grid on;


%%
figure()
plot(torque(:,1),torque(:,2:end)','Linewidth',2)
title(['Torques en Ejes'])
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Torque eje [Nm]');
grid on;

%%
figure()
plot(POS_d(:,1),POS_d(:,2),POS(:,1),POS(:,2),'Linewidth',2)
title(['Trayectoria'])
xlabel('X [mm]');
ylabel('Y [mm]');
legend('Deseada','Actual')
axis equal
grid on;

%%
figure()
plot(sim_q(:,1),POS_err,'Linewidth',2)
title(['Error de seguimiento'])
ylabel('Error [mm]');
xlabel('Tiempo [s]');
xlim([0 Tfin]);
%ylim([0 0.1]);
grid on;
