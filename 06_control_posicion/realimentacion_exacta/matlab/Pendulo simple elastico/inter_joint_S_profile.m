%clear all

% el orden puede ser 2, 4 o 6
orden_interpolacion=8;
% Metodo de Paul=0
metodo_interpolador=1;

idx=0;				% Indice de los vectores (t=idx*tm)
tm=1E-4;			% Tiempo de muestreo
tacc=100e-3;	% Tiempo de aceleración 100ms
vmax=50;			% Velocidad máxima de cada eje (vector columna)
Td=[1 1 0.5]; % Tiempo de movimiento deseado de cada segmento
%theta_n=[90 0 45 45;15 45 0 0]; % Desplazamiento de cada segmento
theta_n=[0 -45 45 45]; % Desplazamiento de cada segmento

A=theta_n(:,1);
for i = 1:size(theta_n,2)-1
    B = theta_n(:,i);
    C = theta_n(:,i+1);
    DA = A-B;
    DC = C-B;
    T1=max([max(max(DC./vmax)),Td(i),2*tacc]);
    
    % Calculo los coeficientes del polinomio de interpolacion
    if metodo_interpolador>0
      if mod(orden_interpolacion,2)==1
        disp("El orden de interpolacion debe ser par")
        return;
      end
      VA=(B-A)/tacc;
      VD=(C-B)/T1;
      n=orden_interpolacion:-1:0;

      M=[(-tacc).^n];
      coef=ones(size(n));
      n_min=n;
      for i=1:orden_interpolacion/2
        coef=coef.*n_min;
        n_min=((n_min-1)>0).*(n_min-1);
        M=[M;coef.*(-tacc).^(n_min);coef.*(tacc).^(n_min)];
      end         
      p_inter=inv(M)*[A';VA';VD';zeros(size(M,2)-3,size(A,1))];
    end
    
    for tseg = -tacc+tm:tm:tacc		% Zona 1
    		idx=idx+1;
        if metodo_interpolador==0 % Metodo de Paul
          theta2p(:,idx) = (DC/T1+DA/tacc)/(2*tacc);
          thetap(:,idx) = (DC/T1)*(tseg+tacc)/(2*tacc) + (DA/tacc)*(tseg-tacc)/(2*tacc);
          theta(:,idx) = (DC/T1)*(tseg+tacc)^2/(4*tacc) + (DA/tacc)*(tseg-tacc)^2/(4*tacc)+B; 
          theta3p(:,idx) = zeros(size(DC));
          theta4p(:,idx) = zeros(size(DC));
        else        
          theta(:,idx) = p_inter'*(tseg.^n)';
          exponente_1=((n-1)>0).*(n-1);
          thetap(:,idx) = p_inter'*(n.*(tseg.^exponente_1))';
          exponente_2=((n-2)>0).*(n-2);
          theta2p(:,idx) = p_inter'*(n.*(exponente_1).*(tseg.^exponente_2))';
          exponente_3=((n-3)>0).*(n-3);
          theta3p(:,idx) = p_inter'*(n.*(exponente_1).*exponente_2.*(tseg.^exponente_3))';
          exponente_4=((n-4)>0).*(n-4);
          theta4p(:,idx) = p_inter'*(n.*(exponente_1).*exponente_2.*exponente_3.*(tseg.^exponente_4))';
       end
    end    
    for tseg = tacc+tm:tm:T1-tacc  % Zona 2
				idx=idx+1;
        theta4p(:,idx) = zeros(size(B));
        theta3p(:,idx) = zeros(size(B));
        theta2p(:,idx) = zeros(size(B));
        thetap(:,idx) = DC/T1;
        theta(:,idx) = (DC/T1)*tseg+B;
    end
    A=theta(:,idx);
end

t=(1:idx)*tm;
sim_theta = [t;[theta;thetap;theta2p;theta3p;theta4p]*pi/180]';

figure
subplot(3,1,1)
title('Interpolación Joint');
plot(t,theta(:,:))
ylabel('\theta_1 [deg]')
grid on
subplot(3,1,2)
plot(t,thetap(:,:))
ylabel('vel_1 [deg/s]')
grid on
subplot(3,1,3)
plot(t,theta2p(:,:))
ylabel('acel_1 [deg/s^2]')
xlabel('tiempo [seg]')
grid on




