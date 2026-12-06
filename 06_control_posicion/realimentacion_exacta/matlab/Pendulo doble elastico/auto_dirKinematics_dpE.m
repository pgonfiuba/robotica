% Cinemática Directa autogenerada
% NO EDITAR DIRECTAMENTE ESTE ARCHIVO
function POSE = auto_dirKinematics_dpE(q)
% Adecuo las variables de entrada
q1=q(1);q2=q(2);

% Tomo los largos de eslabones de la tabla DH
a1=0.200000;a2=0.200000;
% Tomo las longitudes de articulaciones de la tabla DH

% Tomo las rotaciones de articulaciones de la tabla DH


% Matriz de la cinemática directa
POSE(1,1)=cos(q1 + q2);
POSE(1,2)=-sin(q1 + q2);
POSE(1,3)=0;
POSE(1,4)=a2*cos(q1 + q2) + a1*cos(q1);
POSE(2,1)=sin(q1 + q2);
POSE(2,2)=cos(q1 + q2);
POSE(2,3)=0;
POSE(2,4)=a2*sin(q1 + q2) + a1*sin(q1);
POSE(3,1)=0;
POSE(3,2)=0;
POSE(3,3)=1;
POSE(3,4)=0;
POSE(4,1)=0;
POSE(4,2)=0;
POSE(4,3)=0;
POSE(4,4)=1;
