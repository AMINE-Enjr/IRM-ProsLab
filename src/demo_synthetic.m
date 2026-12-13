function demo_synthetic
rng(42);
[X,Y,Z]=meshgrid(1:96,1:96,1:32);
ref=((X-48)/22).^2+((Y-49)/17).^2+((Z-16)/10).^2<=1;
I=0.25+0.35*double(ref)+0.06*randn(size(ref))+0.08*(X/96);
spacing=[0.5 0.5 3];
analyze_prostate(I,spacing,[20 25 76 73],[6 26],ref,fullfile(pwd,'results','synthetic'));
end
