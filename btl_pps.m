%% 2D FRAME ANALYSIS - STAGE 1 (Units: N, mm, MPa)
clear; clc; close all;

%% STEP 1 (FIRST): Input data from CATIA (Material, cross-section properties, node coordinates & wind load)
E  = 200000;                  % Young's modulus (MPa)
r  = 14.0;                    % Outer radius (mm)
t  = 1.5;                     % Wall thickness (mm)
ri = r - t;                   % Inner radius (mm)
A  = pi * (r^2 - ri^2);       % Cross-sectional area (mm^2)
I  = pi * (r^4 - ri^4) / 4;   % Moment of inertia (mm^4)

nodes = [-600, 0;  600, 0;  0, 300;  -400, 500;  400, 500]; % Node coordinates
elems = [1, 4;  2, 5;  4, 5;  1, 3;  3, 5;  2, 3;  3, 4];     % Element connectivity

qx = -26.67 / 1000; % Wind load at 36 m/s: 0.5*1.225*36^2 * 1.2 * 0.028 = 26.67 N/m
nNodes = size(nodes, 1);
nElems = size(elems, 1);
nDOF   = 3 * nNodes;          % 3 DOFs per node: [ux, uz, rot_y]

%% STEP 2 (NEXT): Build local stiffness, rotate via transformation matrix & assemble K
K = zeros(nDOF, nDOF);
F = zeros(nDOF, 1);

for e = 1:nElems
    n1 = elems(e, 1);
    n2 = elems(e, 2);
    [ke, T, fe_loc] = beam2D(nodes(n1,:), nodes(n2,:), E, A, I, qx); % Local stiffness [ke] & T
    
    kg = T' * ke * T;         % Rotate to global stiffness [kg] using transformation matrix T
    fg = T' * fe_loc;         % Rotate to global force [fg]
    
    if e == 1                 % Print Element 1 matrices as sample
        disp('--- Element 1 Local Stiffness [ke] ---'); disp(ke);
        disp('--- Element 1 Global Stiffness [kg] ---'); disp(kg);
    end
    
    idx = [3*n1-2, 3*n1-1, 3*n1, 3*n2-2, 3*n2-1, 3*n2];
    K(idx, idx) = K(idx, idx) + kg; % Assemble into global matrix K
    F(idx)      = F(idx)      + fg; % Assemble into global vector F
end

%% STEP 3 (THEN): Apply fixed boundary conditions at base & solve for displacements
fixed = 1:6;
free  = 7:nDOF;

U = zeros(nDOF, 1);
U(free) = K(free, free) \ F(free); % Solve equilibrium equation for U

disp('--- Nodal Displacements [ux(mm), uz(mm), rot(rad)] ---');
disp(reshape(U, 3, nNodes)');

%% STEP 4 (AFTER THAT): Transform U back to local coordinates for internal forces & max stresses
sigma_max_all = 0;
fprintf('--- Axial forces & Bending Moments & Max Stresses ---\n');

for e = 1:nElems
    n1 = elems(e, 1);
    n2 = elems(e, 2);
    [ke, T, fe_loc] = beam2D(nodes(n1,:), nodes(n2,:), E, A, I, qx);
    
    idx   = [3*n1-2, 3*n1-1, 3*n1, 3*n2-2, 3*n2-1, 3*n2];
    f_loc = ke * (T * U(idx)) - fe_loc;   % Transform U back & compute local forces
    
    N_max = max(abs(f_loc(1)), abs(f_loc(4)));
    M_max = max(abs(f_loc(3)), abs(f_loc(6)));
    sigma = N_max / A + M_max * r / I;    % Compute maximum normal stress
    sigma_max_all = max(sigma_max_all, sigma);
    
    fprintf('Elem %d (%d->%d): N = %7.2f N | M_max = %7.2f N.mm | sigma_max = %.4f MPa\n', ...
        e, n1, n2, f_loc(4), M_max, sigma);
end
fprintf('Global Max Stress: %.4f MPa\n', sigma_max_all);

%% STEP 5 (FINALLY): Plot the deformed shape of the 2D frame
scale = 15000;                % Displacement scale factor
def = nodes + scale * [U(1:3:end), U(2:3:end)];

figure('Color', 'w'); hold on; grid on; axis equal;
for e = 1:nElems
    p1 = elems(e, 1); p2 = elems(e, 2);
    plot([nodes(p1,1), nodes(p2,1)], [nodes(p1,2), nodes(p2,2)], 'k-', 'LineWidth', 1.5);
    plot([def(p1,1),   def(p2,1)],   [def(p1,2),   def(p2,2)],   'r--', 'LineWidth', 1.5);
end
legend('Original', 'Deformed (15000x)');
xlabel('X (mm)'); ylabel('Z (mm)'); title('2D Frame Deformation');

%% HELPER FUNCTION: Build local stiffness [ke], transformation matrix [T] & load [fe_loc]
function [ke, T, fe_loc] = beam2D(p1, p2, E, A, I, qx)
    dx = p2(1) - p1(1);
    dz = p2(2) - p1(2);
    L  = hypot(dx, dz);
    c  = dx / L;
    s  = dz / L;
    
    % Local stiffness matrix [ke] (6x6)
    k1 = E * A / L;
    k2 = E * I / L^3;
    ke = [ k1,    0,      0,   -k1,    0,      0;
            0,  12*k2,  6*L*k2,  0, -12*k2,  6*L*k2;
            0,  6*L*k2, 4*L^2*k2,0, -6*L*k2, 2*L^2*k2;
          -k1,    0,      0,    k1,    0,      0;
            0, -12*k2, -6*L*k2,  0,  12*k2, -6*L*k2;
            0,  6*L*k2, 2*L^2*k2,0, -6*L*k2, 4*L^2*k2 ];
        
    % Transformation matrix [T] (6x6)
    T2 = [c, s, 0; -s, c, 0; 0, 0, 1];
    T  = blkdiag(T2, T2);
    
    % Equivalent nodal load vector [fe_loc] (6x1)
    fa = c * qx;
    fn = -s * qx;
    fe_loc = [fa*L/2; fn*L/2; fn*L^2/12; fa*L/2; fn*L/2; -fn*L^2/12];
end