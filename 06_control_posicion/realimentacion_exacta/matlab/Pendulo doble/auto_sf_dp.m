% Modelo dinámico autogenerado para simulación en simulink
% NO EDITAR DIRECTAMENTE ESTE ARCHIVO
% NOTA IMPORTANTE: las variables numéricas deben estar reemplazadas en el modelo simbólico por sus valores

function [sys,x0,str,ts,simStateCompliance] = auto_sf_dp(t,x,u,flag,X_ini)
switch flag,
	case 0,
		[sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes(X_ini);
	case 1,
		sys=mdlDerivatives(t,x,u);
	case 2,

	case 3,
		sys=mdlOutputs(t,x,u);
	case 9,
		sys = [];
end

function [sys,x0,str,ts,simStateCompliance]=mdlInitializeSizes(X_ini)
sizes = simsizes;
sizes.NumContStates  = 4;
sizes.NumDiscStates  = 0;
sizes.NumOutputs     = 4;
sizes.NumInputs      = 2;
sizes.DirFeedthrough = 0;
sizes.NumSampleTimes = 1;
sys = simsizes(sizes);
x0  = X_ini; % Initialize states
str = [];
ts  = [0 0];
simStateCompliance = "UnknownSimState";
% end mdlInitializeSizes

function sys=mdlDerivatives(t,x,u)
x1=x(1);
x2=x(2);
x3=x(3);
x4=x(4);
u1=u(1);
u2=u(2);
xp(1,1)=x3;
xp(2,1)=x4;
xp(3,1)=(12625.0*(0.9800000000000011368683772161603*cos(x1 + x2) + 3.430000000000003979039320256561*cos(x1) - 0.02*x4*sin(x2)*(x3 + x4) - 0.02*x3*x4*sin(x2)))/(500.0*cos(x2)^2 - 707.0) - (12625.0*u1)/(500.0*cos(x2)^2 - 707.0) - (125.0*(200.0*cos(x2) + 101.0)*(0.9800000000000011368683772161603*cos(x1 + x2) + 0.02*x3^2*sin(x2)))/(500.0*cos(x2)^2 - 707.0) + (125.0*u2*(200.0*cos(x2) + 101.0))/(500.0*cos(x2)^2 - 707.0);
xp(4,1)=(125.0*(400.0*cos(x2) + 661.0)*(0.9800000000000011368683772161603*cos(x1 + x2) + 0.02*x3^2*sin(x2)))/(500.0*cos(x2)^2 - 707.0) - (125.0*u2*(400.0*cos(x2) + 661.0))/(500.0*cos(x2)^2 - 707.0) + (125.0*u1*(200.0*cos(x2) + 101.0))/(500.0*cos(x2)^2 - 707.0) - (125.0*(200.0*cos(x2) + 101.0)*(0.9800000000000011368683772161603*cos(x1 + x2) + 3.430000000000003979039320256561*cos(x1) - 0.02*x4*sin(x2)*(x3 + x4) - 0.02*x3*x4*sin(x2)))/(500.0*cos(x2)^2 - 707.0);
sys = xp;
% end mdlDerivatives

function sys=mdlOutputs(t,x,u)
sys = x;
% end mdlOutputs

