% Modelo dinámico ejemplo spong 10.3.4 para simulación en simulink

function [sys,x0,str,ts,simStateCompliance] = pendulo_elastico_sf(t,x,u,flag,X_ini,param)
switch flag,
	case 0,
		[sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes(X_ini);
	case 1,
        x1=x(1); x2=x(2); x3=x(3); x4=x(4);
        I = param(1);
        k = param(2);
        J = param(3);
        MgL = param(4);
        sys = [x2;  -(k*(x1 - x3) + MgL*sin(x1))/I; x4;(u + k*(x1 - x3))/J];
	case 2,
        sys = [];
	case 3,
		sys=x;
	case 9,
		sys = [];
end

function [sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes(X_ini)
sizes = simsizes;
sizes.NumContStates  = 4;
sizes.NumDiscStates  = 0;
sizes.NumOutputs     = 4;
sizes.NumInputs      = 1;
sizes.DirFeedthrough = 2;
sizes.NumSampleTimes = 1;
sys = simsizes(sizes);
x0  = X_ini; % Initialize states
str = [];
ts  = [0 0];
simStateCompliance = "UnknownSimState";
% end mdlInitializeSizes

