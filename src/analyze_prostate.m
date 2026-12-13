function [T,M]=analyze_prostate(I,spacing,roi,z,ref,out)
% ROI = [xmin ymin xmax ymax]; z = [first last]; spacing in mm.
assert(ndims(I)==3 && all(isfinite(I(:))),'Expected finite 3D volume.');
assert(numel(spacing)==3 && all(isfinite(spacing)) && all(spacing>0),'Invalid voxel spacing.');
assert(all(roi==round(roi)) && roi(1)>=1 && roi(2)>=1 && roi(3)<=size(I,2) && roi(4)<=size(I,1) && roi(3)-roi(1)>=8 && roi(4)-roi(2)>=8,'Invalid ROI.');
assert(numel(z)==2 && all(z==round(z)) && z(1)>=1 && z(2)<=size(I,3) && z(1)<=z(2),'Invalid slices.');
if ~isempty(ref), assert(isequal(size(ref),size(I)),'Reference size mismatch.'); ref=logical(ref); end
methods={'Otsu';'K-means';'Chan-Vese'};
M=cell(3,1); for j=1:3, M{j}=false(size(I)); end
rows=roi(2):roi(4); cols=roi(1):roi(3);
[X,Y]=meshgrid(linspace(-1,1,numel(cols)),linspace(-1,1,numel(rows)));
seed=(X/0.65).^2+(Y/0.65).^2<=1;
core=(X/0.25).^2+(Y/0.25).^2<=1;
for k=z(1):z(2)
    A=I(rows,cols,k);
    if max(A(:))==min(A(:)), continue; end
    A=adapthisteq(medfilt2(mat2gray(A),[3 3],'symmetric'));
    O=A>graythresh(A);
    K=cluster_two(A);
    if nnz(O & core)<nnz(~O & core), O=~O; end
    if nnz(K & core)<nnz(~K & core), K=~K; end
    C=activecontour(A,seed,100,'Chan-Vese');
    candidates={O,K,C};
    for j=1:3
        B=imfill(imclose(candidates{j},strel('disk',2,0)),'holes');
        cc=bwconncomp(B,8); best=0; score=-Inf;
        for n=1:cc.NumObjects
            idx=cc.PixelIdxList{n};
            [yy,xx]=ind2sub(size(B),idx);
            overlap=nnz(core(idx));
            if overlap==0, continue; end
            s=overlap-0.01*hypot(mean(xx)-(size(B,2)+1)/2,mean(yy)-(size(B,1)+1)/2);
            if s>score, best=n; score=s; end
        end
        B=false(size(B)); if best>0, B(cc.PixelIdxList{best})=true; end
        M{j}(rows,cols,k)=B;
    end
end
V=zeros(3,1); D=nan(3,1); E=D; R=D;
for j=1:3
    [V(j),D(j),E(j),R(j)]=measure_mask(M{j},spacing,ref);
end
T=table(methods,V,R,D,E,'VariableNames',{'Method','Volume_mL','Reference_mL','Dice','RelativeError_pct'});
disp(T);
if ~exist(out,'dir'), mkdir(out); end
save(fullfile(out,'segmentation.mat'),'M','T','spacing','roi','z','methods');
writetable(T,fullfile(out,'metrics.csv'));
k=round(mean(z));
f=figure('Visible','off','Position',[100 100 1100 650]);
subplot(2,3,1); imshow(I(:,:,k),[]); title('Original T2');
subplot(2,3,2); imshow(I(:,:,k),[]); hold on;
if ~isempty(ref), contour(double(ref(:,:,k)),[0.5 0.5],'g'); end
title('Reference (if supplied)');
for j=1:3
    subplot(2,3,j+3); imshow(I(:,:,k),[]); hold on;
    if any(M{j}(:,:,k),'all'), contour(double(M{j}(:,:,k)),[0.5 0.5],'r'); end
    title(sprintf('%s: %.2f mL',methods{j},V(j)));
end
exportgraphics(f,fullfile(out,'contours.png')); close(f);
f=figure('Visible','off','Position',[100 100 1100 400]);
for j=1:3
    subplot(1,3,j);
    if any(M{j}(:))
        P=padarray(single(M{j}),[1 1 1],0,'both');
        S=isosurface(P,0.5);
        % MATLAB NIfTI array dimensions 1,2,3 correspond to voxel spacing 1,2,3.
        S.vertices=(S.vertices-2).*spacing([2 1 3]);
        patch(S,'FaceColor',[0.2 0.65 0.8],'EdgeColor','none');
        axis equal tight; view(3); camlight; lighting gouraud;
        xlabel('Column (mm)'); ylabel('Row (mm)'); zlabel('Slice (mm)');
    end
    title(methods{j});
end
exportgraphics(f,fullfile(out,'surfaces.png')); close(f);
end

function B=cluster_two(A)
% Deterministic two-cluster Lloyd iteration, no Statistics Toolbox.
v=A(:); c=[min(v),max(v)];
for i=1:50
    labels=abs(v-c(2))<abs(v-c(1));
    if all(labels)||~any(labels), break; end
    next=[mean(v(~labels)),mean(v(labels))];
    if max(abs(next-c))<1e-6, c=next; break; end
    c=next;
end
B=reshape(abs(v-c(2))<abs(v-c(1)),size(A));
end
