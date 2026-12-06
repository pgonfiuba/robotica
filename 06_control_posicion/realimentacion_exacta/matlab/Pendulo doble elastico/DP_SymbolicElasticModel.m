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
% Script para realizar el estudio completo de un robot Doble Pendulo con
% junta elástica.
% Se obtienen las matrices de la cinemática, las matrices de la dinámica, y
% la representación en variables de estado en el vector xp(x,u)

clear all 

global q;

% Nombre del modelo a generar. Si el string está vacío no se escriben las
% functiones correpondientes
if ~exist('model_name')
    model_name='dpE';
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

%% Cálculo de las matrices de la dinámica
fprintf('Calculando las matrices de la dinámica\n');
calcDynamicMatrices;
        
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

d_param = [m' mxg' myg' mzg'];
d_param = [m' mxg' myg' mzg' Jm' Bm' Fcm'];
d_param_val = [masa_eslabon(1:N_axis)'  mg_eslabon(1,:)   mg_eslabon(2,:)    mg_eslabon(3,:)  ];
d_param_val = [masa_eslabon(1:N_axis)'  mg_eslabon(1,:)   mg_eslabon(2,:)    mg_eslabon(3,:) J_motor' B_motor' Fc_motor' ];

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
Ns = vpa(simplify(subs(N,  [c_param d_param], [c_param_val d_param_val])));
fprintf('OK\n');

fprintf('Definiendo el set de variables motor y el vector de entradas u ... ');
% Variables del motor y sus derivadas
thetaM = sym('thetaM',[N_axis 1],'real');
thetaM_p = sym('thetaM_p',[N_axis 1],'real');
thetaM_2p = sym('thetaM_2p',[N_axis 1],'real');

% Entrada
u = sym('u',[N_axis 1],'real');
fprintf('OK\n');

fprintf('Planteo de las ecuaciones diferenciales del modelo ... ');
% Calculo la reduccion de las transmisiones
R = inv(Ns);
% Calculo el torque transmitido a traves de la junta elastica
tau_e = diag(Ke)*(R*thetaM - q);
% Calculo la aceleración de las variables articulares del mecanismo con el
% modelo directo
q_2p = inv(Ms)*( tau_e - Cs*q_p -Gs);
% Calculo la aceleración en las variables del motor
thetaM_2p = vpa(simplify(inv(diag(J_motor))*(diag(Km)*u -diag(B_motor)*thetaM_p - R*tau_e )));
fprintf('OK\n');

fprintf('Planteo del modelo en VE ... ');
% Modelo en VE de la planta
n = N_axis*4;
x = sym('x',[n 1],'real');

% Asignacion de VE
% Vector de estados             x = [q q_p thetaM thetaM_p]
% Vector de estados derivado   xp = [q_p; q_2p;thetaM_p;thetaM_2p];
xp(0*N_axis+(1:N_axis),1) = x(1*N_axis+(1:N_axis));
xp(1*N_axis+(1:N_axis),1) = subs(q_2p, [q; q_p;thetaM;thetaM_p], [x]);
xp(2*N_axis+(1:N_axis),1) = x(3*N_axis+(1:N_axis));
xp(3*N_axis+(1:N_axis),1) = subs(thetaM_2p, [q; q_p;thetaM;thetaM_p], [x]);
fprintf('OK\n');

fprintf('Salvando datos del workspace ... ');
save([model_name '.mat'])
fprintf('OK\n');