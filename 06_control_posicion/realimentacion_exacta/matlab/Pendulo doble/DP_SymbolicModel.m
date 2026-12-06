%**************************************************************************
% Copyright (C) 2020 by Pablo Gonzalez <pgonzal@gmail.com>
%
% This program is free software: you can redistribute it and/or modify
% it under the terms of the GNU General Public License as published by
% the Free Software Foundation, either version 3 of the License, or
% (at your option) any later version.
%
% This program is distributed in the hope that it will be useful,
% but WITHOUT ANY WARRANTY; without even the implied warranty of
% MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
% GNU General Public License for more details.
%
% You should have received a copy of the GNU General Public License
% along with this program.  If not, see <http://www.gnu.org/licenses/>.
%**************************************************************************
%
% Script para realizar el estudio completo de un robot Doble Pendulo
% Se obtienen las matrices de la cinemática, el Jacobiano de velocidades,
% las matrices de la dinámica, y la S-function para Simulink

global q;

% Nombre del modelo a generar. Si el string está vacío no se escriben las
% functiones correpondientes
if ~exist('model_name')
    model_name='dp';
    addpath('../robotMF/modelizador/src')
end

% Levanto los datos de la cinemática y la dinámica del manipulador
DP_DynParams;

fprintf('************************************************\nModelizando robot definido por los parámetros DH\n');
disp(table(DH(:,1),DH(:,2),DH(:,3),DH(:,4), 'VariableNames',{'a', 'd', 'alpha','theta'}));

%% Calculo el problema cinematico directo
fprintf('Calculando la cinemática directa ...');
calcKinematics;
fprintf('OK\n');
if length(model_name)>0
    filename = ['auto_dirKinematics_' model_name];
    writeKinematicModel(filename,W);
end

%% Cálculo el Jacobiano. 
% J_referencia_vel = 2; 
% J_referencia_omega = 2;
% J_punto_calc = 2;
% fprintf('Calculando el Jacobiano de la terna %d referido a la terna %d para posición y %d para rotación ...',J_punto_calc,J_referencia_vel,J_referencia_omega);
% J = calcJacobian(A,J_punto_calc,J_referencia_vel,J_referencia_omega);
% J_red = [J(1:2,:)];
% eq_sing=[det(J_red)==0];
% fprintf('OK\n');
% fprintf('Condición de singularidad: %s\n',eq_sing);

%% Cálculo de las matrices de la dinámica
fprintf('Calculando las matrices de la dinámica\n');
calcDynamics;

%% Cálculo del regresor de la dinámica
% Opcionalmente puedo indicar los parámetros conocidos, así el regresor 
% queda desensablado en 2: K_kn y K_un
if ~exist('known_params')
    known_params=[m' myg' Jm' Bm' Fcm'];
end

% Calculo el regresor en función de las matrices de las dinámicas
% simplificadas
calcRegressor;
        
%% Parámetros conocidos
% Asigno los valores de los parámetros cinemáticos y dinámicos para armar
% el simulador y preparo el vector de valores para los parámetros conocidos
% del regresor. En el caso del simulador TENGO que conocer todos los
% parámetros. En el caso del regresor solo conozco algunos
DH_vals = DH(:,2);
DH_vals(joint_type=='p') = DH(joint_type=='p',4);
DH_vars = d;
DH_vars(joint_type=='p') = theta(joint_type=='p');

% Obtengo el parámetro m*rg
mg_eslabon = rg_eslabon(1:3,1:N_axis).*repmat(masa_eslabon(1:N_axis),1,3)';
% Calculo los momentos de inercia respecto de la terna del eslabón
for idx=1:N_axis
    RgRg = getSkew(rg_eslabon(:,idx))*getSkew(rg_eslabon(:,idx));
    Io_eslabon{idx} = Ig_eslabon{idx}-masa_eslabon(idx)*RgRg;
end

c_param = [a(a~=0)'         DH_vars(DH_vars~=0)'     ];
c_param_val = [DH(a~=0,1)'   DH_vals(DH_vars~=0)'     ];

d_param = [m' mxg' myg' mzg' Jm' Bm' Fcm'];
d_param_val = [masa_eslabon(1:N_axis)'  mg_eslabon(1,:)   mg_eslabon(2,:)    mg_eslabon(3,:) J_motor' B_motor' Fc_motor' ];
%d_param_l = [masa_eslabon_l(1:N_axis)'  mxg_l' myg_l' mzg_l' J_motor_l' B_motor_l' Fc_motor_l' N_reductor_l' ];
%d_param_u = [masa_eslabon_u(1:N_axis)'  mxg_u' myg_u' mzg_u' J_motor_u' B_motor_u' Fc_motor_u' N_reductor_u' ];

for idx=1:N_axis        
    d_param = [N(idx,:) d_param I0xx(idx) I0xy(idx) I0xz(idx) I0yy(idx) I0yz(idx) I0zz(idx)];
    d_param_val = [N_val(idx,:)  d_param_val Io_eslabon{idx}(1,1) Io_eslabon{idx}(1,2) Io_eslabon{idx}(1,3) Io_eslabon{idx}(2,2) Io_eslabon{idx}(2,3) Io_eslabon{idx}(3,3)];
%    d_param_l = [d_param_l 0 -100 -100 0 -100 0];
%    d_param_u = [d_param_u 100 100 100 100 100 100];
end

% Reemplazo los valores conocidos para que la s-function dependa solo de
% las variables de estado
fprintf('Reemplazando valores conocidos en el modelo ... ');
Ms = vpa(simplify(subs(M,  [c_param d_param], [c_param_val d_param_val])));
Cs = vpa(simplify(subs(C,  [c_param d_param], [c_param_val d_param_val])));
Gs = vpa(simplify(subs(G,  [c_param d_param], [c_param_val d_param_val])));
Frs = vpa(simplify(subs(Fr,  [c_param d_param], [c_param_val d_param_val])));
Ns = vpa(simplify(subs(N,  [c_param d_param], [c_param_val d_param_val])));
fprintf('OK\n');

% Reemplazo los valores conocidos de la cinemática para que la función del 
% regresor dependa solo de las posiciones y sus derivadas
fprintf('Reemplazando valores conocidos en el regresor ... ');
p_kn_val = double(subs(p_kn, d_param, d_param_val));
p_un_val = double(subs(p_un, d_param, d_param_val));
K_kns = vpa(simplify(subs(K_kn, [c_param d_param], [c_param_val d_param_val])));
K_uns = vpa(simplify(subs(K_un, [c_param d_param], [c_param_val d_param_val])));
fprintf('OK\n');

% Escribo el archivo con la dinámica
if length(model_name)>0
    filename=['auto_sf_' model_name];
    filename_mat=['auto_DynMatrix_' model_name];
    fprintf('Generando archivo %s.m S-Function nivel 1 para Simulink ... ',filename);
    writeDynamicModel(filename,filename_mat,q,q_p,Ms,Cs,Gs,Frs,Ns);
    fprintf('OK\n');

    filename=['auto_reg_' model_name];
    fprintf('Generando archivo %s.m Regresor de la dinámica ... ',filename);
    writeDynamicRegressor(filename,K_uns,K_kns,p_kn,p_kn_val,q,q_p,q_2p);
    fprintf('OK\n');
    
    filename=['auto_param_' model_name];
    fprintf('Generando archivo %s.m Parámetros del robot para comprobar identificacion ... ',filename);

    % Valores reales de los parametros a estimar
    writeParams(filename,DH,p_kn,p_kn_val,p_un,p_un_val);
    fprintf('OK\n');    
end

