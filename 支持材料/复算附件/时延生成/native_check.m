function [T,src,Z] = native_check()
% Optional MATLAB comparison. The audited calculations use normal5.py.
% Run [T,src,Z] = native_check; in a new MATLAB session.
% T rows follow message order; columns run through profiles within panels.
old = rng;
restore = onCleanup(@() rng(old)); %#ok<NASGU>
rng(0,'v5normal');
n = 12000;
Z = randn(27*n,1);
k = [6 0 7 1 3 8 9 13 15 17 10 19 21 23 25 2 4 6 8 10];
mu = [1.052 1.215 1.268 2.648 3.473 1.265 1.763 1.859 3.839 5.164 ...
      1.484 2.485 2.659 5.914 8.627 2.179 4.387 4.753 8.647 12.304];
sigma = [.15 .16 .13 .18 .23 .15 .15 .15 .18 .20 .15 .17 .17 .22 .24 .15 .17 .18 .20 .23];
cut = [.90 1.10 1.18 2.30 3 1.09 1.60 1.74 3.40 4.60 1.27 2.10 2.45 5.50 8.15 1.96 4.13 4.57 8.15 11.92];
T = zeros(n,20);
src = zeros(n,20);
for j = 1:20
    x = mu(j) + sigma(j) * Z(k(j)*n+(1:2*n));
    rows = find(x>=cut(j),n,'first');
    src(:,j) = k(j)*n+rows(:);
    T(:,j) = sscanf(sprintf('%.5g\n',x(rows)),'%f');
end
% These quantities only check output and are not used in generation.
show = [1 2 3 85500 97938 131636 213558 312299 324000]';
target = [-.4325648115282207 -1.665584378238097 .12533230647483068 ...
           3.2906597330473586 4.428894530600642 3.9773564184424686 ...
          -2.7913122732279545 1.1351201113167844 .9263882105764344]';
fprintf('      index           native             Python        delta\n');
fprintf('%11d    % .12f     % .12f    % .4g\n',[show Z(show) target Z(show)-target]');
fprintf('      col         mean (ms)    last source index\n');
fprintf('%9d     %12.9f    %10d\n',[(1:20);mean(T);src(end,:)]);
if max(abs(Z(show)-target)) > 1e-5
    warning('Stream differs at check positions. Check generator and version.');
end
end
