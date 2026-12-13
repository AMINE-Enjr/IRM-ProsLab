function [V,D,E,R]=measure_mask(mask,spacing,ref)
assert(numel(spacing)==3 && all(isfinite(spacing)) && all(spacing>0),'Invalid spacing.');
mask=logical(mask); V=nnz(mask)*prod(double(spacing))/1000;
D=NaN; E=NaN; R=NaN;
if isempty(ref), return; end
assert(isequal(size(mask),size(ref)),'Reference grid mismatch.');
ref=logical(ref); R=nnz(ref)*prod(double(spacing))/1000;
den=nnz(mask)+nnz(ref);
if den==0, D=1; else, D=2*nnz(mask & ref)/den; end
if R>0, E=100*abs(V-R)/R; end
end
