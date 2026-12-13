function run_project
% Interactive NIfTI workflow; all distances must be in millimetres.
[f,p]=uigetfile({'*.nii;*.nii.gz','NIfTI'},'Select T2 MRI');
if isequal(f,0), return; end
file=fullfile(p,f); info=niftiinfo(file); I=double(niftiread(info));
assert(ndims(I)==3 && all(isfinite(I(:))),'Use a finite 3D T2 volume.');
assert(strcmpi(info.SpaceUnits,'Millimeter'),'NIfTI spatial units must be mm.');
spacing=double(info.PixelDimensions(1:3));
a=inputdlg({'First prostate slice','Last prostate slice'},'Slice limits',1,{'1',num2str(size(I,3))});
if isempty(a), return; end
z=str2double(a); assert(all(isfinite(z)) && all(z==round(z)) && z(1)>=1 && z(2)<=size(I,3) && z(1)<=z(2),'Invalid slice range.');
h=figure; imshow(I(:,:,round(mean(z))),[]); title('Draw ROI with margin, then double-click');
r=drawrectangle; wait(r); pos=r.Position; close(h);
x1=max(1,floor(pos(1))); y1=max(1,floor(pos(2)));
x2=min(size(I,2),ceil(pos(1)+pos(3))); y2=min(size(I,1),ceil(pos(2)+pos(4)));
roi=[x1 y1 x2 y2]; ref=[];
[g,q]=uigetfile({'*.nii;*.nii.gz','NIfTI'},'Optional reference mask (Cancel to skip)');
if ~isequal(g,0)
    ri=niftiinfo(fullfile(q,g));
    assert(isequal(ri.ImageSize,info.ImageSize) && strcmpi(ri.SpaceUnits,info.SpaceUnits) && max(abs(double(ri.PixelDimensions(1:3))-spacing))<1e-5 && max(abs(ri.Transform.T(:)-info.Transform.T(:)))<1e-4,'Reference must be on same physical grid.');
    raw=niftiread(ri); assert(all(isfinite(raw(:))) && all(raw(:)>=0),'Invalid reference labels.');
    ref=raw>0;
end
out=fullfile(pwd,'results',datestr(now,'yyyymmdd_HHMMSSFFF'));
analyze_prostate(I,spacing,roi,z,ref,out);
end
