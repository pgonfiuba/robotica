%% Prueba de un péndulo doble con articulación elásticas
% Linealizado en forma exacta y controlado por torque computado
% El vector de estado es
% x = [posicion_ejes;velocidad_ejes;posicion_motores;velocidad_motores]
% Suponemos que podemos medir todas esas variables y se realiza una
% linealización exacta.

close all; clear all
load('dpE.mat')

%% Corriendo generador de trayectorias suaves. Necesito curvas con derivada
% cuarta 
sim_theta = inter_joint_S_profile([0 -45 45 45; 0 -90 0 0],[1 1 0.5]);


%% Calculo del control
% Diseño la respuesta del lazo ubicando polos. Como es un sistema de cuarto
% orden debo especificar 4 polos.
s=zpk([],[-30 -30 -150 -150],1);
%s=zpk([],[-100 -100 -300 -300],1);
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
%X_ini(1)=.0001

% Parametros de la simulación
Tfin = sim_theta(end,1);

% Ejecución de la simulación
simOut = sim('banco_doble_pendulo_elastico','SimulationMode','normal');
sim_q = simOut.get('q'); 
sim_qp = simOut.get('qp'); 
sim_thetaM = simOut.get('thetaM'); 
sim_thetaMp = simOut.get('thetaMp'); 
torque = simOut.get('torque'); 

%% Cálculo de la trayectoria
POS = [];
POS_d = [];
for i=1:size(sim_q,1)
    A_aux = auto_dirKinematics_dpE(sim_q(i,4:5));
    POS(i,1:2) = A_aux(1:2,4)'*1000;
    A_aux = auto_dirKinematics_dpE(sim_q(i,2:3));
    POS_d(i,1:2) = A_aux(1:2,4)'*1000;
end
POS_err = sqrt(sum((POS-POS_d)'.^2));


%%
figure(); 
subplot(2,1,1)
plot(sim_q(:,1),sim_q(:,4:5),'Linewidth',2);
%xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel(['Posicion [rad]']);
legend('Eje 1','Eje 2','Location','southeast');
grid on;
subplot(2,1,2)
plot(sim_qp(:,1),sim_qp(:,2:3),'Linewidth',2);
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel(['Velocidad [rad/s]']);
legend('Eje 1','Eje 2','Location','southeast');
grid on;

%%
figure(); 
subplot(2,1,1)
plot(sim_q(:,1),sim_thetaM(:,2:3)./N_reductor'-sim_q(:,4:5),'Linewidth',2)
%xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel(['Torsión [rad]']);
legend('Eje 1','Eje 2','Location','northeast');
grid on;
subplot(2,1,2)
plot(torque(:,1),diag(Km.*N_reductor)*torque(:,2:end)','Linewidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Torque eje [Nm]');
legend('Eje 1','Eje 2','Location','northeast');
grid on;

%%
figure(); 
subplot(2,1,1)
plot(sim_q(:,1),sim_q(:,2:3)-sim_q(:,4:5),'Linewidth',2)
%xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel(['Error [rad]']);
legend('Eje 1','Eje 2','Location','southeast');
grid on;
subplot(2,1,2)
plot(sim_q(:,1),POS_err,'Linewidth',2)
xlabel('Tiempo [s]');
xlim([0 Tfin]);
ylabel('Error cartesiano[mm]');
grid on;

