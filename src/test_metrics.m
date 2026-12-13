function test_metrics
A=false(10,10,10); A(1:5,1:5,1:4)=true;
[V,D,E,R]=measure_mask(A,[1 2 3],A);
assert(abs(V-0.6)<1e-12 && D==1 && E==0 && R==V);
B=false(size(A)); B(1:5,1:5,1:2)=true;
[~,D,E]=measure_mask(B,[1 2 3],A);
assert(abs(D-2/3)<1e-12 && abs(E-50)<1e-12);
[V,D,E,R]=measure_mask(false(size(A)),[1 2 3],false(size(A)));
assert(V==0 && D==1 && isnan(E) && R==0);
disp('Metric tests passed.');
end
