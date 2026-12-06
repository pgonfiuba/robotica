%% Parámetros cinemáticos
% Variables globales del modelo cinemático
global DH N_axis joint_type g;

% Parametros DH
% Los parámetros DH se almacenan en las columnas de la matriz DH
% DH=[a d alpha theta];
DH=[0 0 0 0];
N_axis=size(DH,1);

% Definición del tipo de juntas
joint_type = ['r']';

%% Montaje del robot 
g = [9.8 0 0]'; 

%% Parámetros dinámicos

% Datos de la dinámica
masa_eslabon = [1];

% Posiciones de los centros de masas de los eslabones expresados en sus
% respectivas ternas
rg_eslabon = [0.2 0 0]';

% Tensores de inercia de los eslabones calculados al centro de masa y
% expresados en sus propias ternas 
% El dato que manejo es que Iozz es 10^-3- Hago esta cuenta porque tengo
% que entrar con Igzz
Igzz_eslabon = 10^-3 - masa_eslabon(1)*rg_eslabon(1)^2 ;
Ig_eslabon{1} = [0 0 0;0 0 0; 0 0 Igzz_eslabon(1)]; 

global J_motor B_motor Fc_motor N_reductor

% Datos obtenidos de teachpendant
J_motor = [0]';
%B_motor = 0.01;
B_motor = 0;
Fc_motor = 0 ;
N_reductor =[1]';
N_val = diag(N_reductor);
% Simplifico las posiciones nulas de la matriz de transmisión
N(N_val==0)=0;

%% Parametros de los ejes
axisParam.torque_motor_max = -1;
axisParam.N_axis = N_axis;
axisParam.q_offset = [0]';
axisParam.q_scale = [1]';
axisParam.Torque_scale = [1]';
% Agregué un parámetro 0.8 de seguridad
axisParam.q_min = [-pi -pi]'*0.8 + axisParam.q_offset;
axisParam.q_max = [pi pi]'*0.8 + axisParam.q_offset;

% Agregué un parámetro 0.7 de seguridad
axisParam.qp_max = [415/180*pi 659/180*pi ]' *  0.7;
axisParam.q2p_max = 2*axisParam.qp_max/(0.2)  *0.7; 


