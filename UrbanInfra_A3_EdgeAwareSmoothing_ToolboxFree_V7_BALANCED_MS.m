function UrbanInfra_A3_EdgeAwareSmoothing_ToolboxFree_V6_BUILDINGBOOST()
% A3: Softmax + edge-aware probability smoothing (toolbox-free, base MATLAB only)
% V5_FASTPLUS: Faster (precomputed maps) + richer statistical features (skewness/texture/edge density)
% - Auto-download dataset
% - 5-fold CV (image-level)
% - Saves normalized confusion + qualitative (Original | GT | Pred raw | Pred smoothed | Error overlay)

clc; close all;
seed=0; rng(seed);

ZIP_TAG    = 'https://github.com/DevalJadav/UrbanInfra-Segmentation/releases/download/v1.0-data/dataset.zip';
ZIP_LATEST = 'https://github.com/DevalJadav/UrbanInfra-Segmentation/releases/latest/download/dataset.zip';

DATA_ROOT = fullfile(pwd,'data/dataset');
OUT_DIR   = fullfile(pwd,'results_A3_V6_BUILDINGBOOST');
if ~exist(OUT_DIR,'dir'), mkdir(OUT_DIR); end

IMG_DIR = fullfile(DATA_ROOT,'images');
MSK_DIR = fullfile(DATA_ROOT,'masks');

classNames = {'Building','Land','Road','Vegetation','Water'};
classRGB = uint8([ ...
    hex2rgb('3C1098'); ...
    hex2rgb('8429F6'); ...
    hex2rgb('6EC1E4'); ...
    hex2rgb('FEDD3A'); ...
    hex2rgb('E2A929')]);

SCALE = 0.60;  % faster (still keeps reasonable detail)
KFOLDS = 5;
N_PER_CLASS = [6500 4500 12000 4000 6000];  % rebalance: slightly less Building, slightly more Land (helps reduce Land→Building)
MAX_PER_IMAGE = 16000;

EPOCHS = 40;  % faster training
LR = 0.12;
L2 = 2e-4;
BATCH = 4096;


EVAL_BATCH = 400000; % larger chunks = faster, adjust down if RAM is low % evaluate in pixel chunks to avoid out-of-memory
MAX_TOTAL_TRAIN = 500000; % speed + memory cap % cap training pixels (subsample if exceeded)
SMOOTH_ITERS = 3;
EDGE_THR = 0.14;  % slightly lower to avoid over-smoothing across edges

% Class-specific smoothing strength (0=no smoothing, 1=full smoothing)
SMOOTH_ALPHA = [0.45 0.60 0.10 0.55 0.50];  % reduce Building smoothing to avoid bleeding into Land/Vegetation
ROAD_KEEP_PROB  = 0.40;  % protect confident road pixels
BUILD_KEEP_PROB = 0.25;  % allow smoothing to correct isolated Building false-positives (Land→Building reduction)
CONF_KEEP      = 0.85;  % do not smooth very confident pixels (any class)
LOGIT_BIAS    = single([-0.08 0.05 0 0 0]);  % logit calibration (reduce Building over-prediction, boost Land a bit)
SAVE_QUAL     = true; % set false for faster run (skips qualitative PNGs)

[IMG_DIR, MSK_DIR] = ensureDataset(ZIP_TAG, ZIP_LATEST, DATA_ROOT, IMG_DIR, MSK_DIR);
pairs = matchPairs(IMG_DIR, MSK_DIR);
if isempty(pairs), error('No image/mask pairs found.'); end
fprintf('[DATA] Matched pairs: %d\n', numel(pairs));

folds = makeFolds(numel(pairs), KFOLDS, seed);

C = numel(classNames);
acc=zeros(KFOLDS,1); macroF1=zeros(KFOLDS,1); miou=zeros(KFOLDS,1);
Csum=zeros(C,C);

for f=1:KFOLDS
    te = folds{f};
    tr = setdiff(1:numel(pairs), te);

    fprintf('\n[A3] Fold %d/%d (train=%d test=%d)\n', f, KFOLDS, numel(tr), numel(te));

    [XtrRaw, ytr] = samplePixels(pairs, tr, classRGB, SCALE, N_PER_CLASS, MAX_PER_IMAGE);


    % --- Cap total training pixels to avoid RAM blowups ---
    if size(XtrRaw,1) > MAX_TOTAL_TRAIN
        sel = randperm(size(XtrRaw,1), MAX_TOTAL_TRAIN);
        XtrRaw = XtrRaw(sel,:);
        ytr = ytr(sel);
    end
    XtrRaw = single(XtrRaw);
    % --- Global standardisation (fit on training pixels only) ---
    [Xtr, mu, sd] = standardizeFit(XtrRaw);
    Xtr = [Xtr ones(size(Xtr,1),1)]; % bias term


    mu = single(mu); sd = single(sd);
    % --- Mild class weighting (helps rare classes) ---
    counts = accumarray(ytr, 1, [C 1]);
    classW = 1 ./ sqrt(max(1, counts));
    classW = classW / mean(classW);
    extra = ones(1,C); extra(1)=1.9; extra(3)=2.3; extra(5)=1.2; % stronger boost for Building + Road
    classW = classW(:)'.*extra;
    classW = classW / mean(classW);
    classW = min(max(classW, 0.6), 3.0);  % clip

    W = softmaxTrain(Xtr, ytr, C, EPOCHS, LR, L2, BATCH, classW);

    W = single(W);
    [Cmat,a,mf1,mIoU] = evalA3(pairs, te, classRGB, SCALE, W, mu, sd, LOGIT_BIAS, SMOOTH_ITERS, EDGE_THR, SMOOTH_ALPHA, ROAD_KEEP_PROB, BUILD_KEEP_PROB, CONF_KEEP, EVAL_BATCH);
    Csum=Csum+Cmat;
    acc(f)=a; macroF1(f)=mf1; miou(f)=mIoU;
    fprintf('[A3] Acc=%.4f MacroF1=%.4f mIoU=%.4f\n', a, mf1, mIoU);
end

save(fullfile(OUT_DIR,'cv_metrics.mat'),'acc','macroF1','miou','Csum');
plotConfNorm(Csum, classNames, fullfile(OUT_DIR,'cv_confusion_norm.png'), 'A3 Confusion (row-norm)');

% Qualitative (train on all except fold1)
holdout=folds{1};
trainAll=setdiff(1:numel(pairs),holdout);
[XtrRaw,ytr]=samplePixels(pairs,trainAll,classRGB,SCALE,N_PER_CLASS,MAX_PER_IMAGE);


% --- Cap total training pixels to avoid RAM blowups ---
if size(XtrRaw,1) > MAX_TOTAL_TRAIN
    sel = randperm(size(XtrRaw,1), MAX_TOTAL_TRAIN);
    XtrRaw = XtrRaw(sel,:);
    ytr = ytr(sel);
end
XtrRaw = single(XtrRaw);
[Xtr,mu,sd]=standardizeFit(XtrRaw);
Xtr=[Xtr ones(size(Xtr,1),1)]; % bias term


mu = single(mu); sd = single(sd);
counts = accumarray(ytr, 1, [C 1]);
classW = 1 ./ sqrt(max(1, counts));
classW = classW / mean(classW);
extra = ones(1,C); extra(1)=1.9; extra(3)=2.3; extra(5)=1.2; % stronger boost for Building + Road
classW = classW(:)'.*extra;
classW = classW / mean(classW);
classW = min(max(classW, 0.6), 3.0);  % clip

W=softmaxTrain(Xtr,ytr,C,EPOCHS,LR,L2,BATCH,classW);
W = single(W);
if SAVE_QUAL
    saveQualA3(pairs, holdout, classRGB, classNames, SCALE, W, mu, sd, LOGIT_BIAS, SMOOTH_ITERS, EDGE_THR, SMOOTH_ALPHA, ROAD_KEEP_PROB, BUILD_KEEP_PROB, CONF_KEEP, OUT_DIR, EVAL_BATCH);
end

fprintf('\n[A3] Saved in: %s\n', OUT_DIR);
end

%% ========================= Softmax =========================
function W = softmaxTrain(X, y, C, epochs, lr, l2, batch, classW)
% Softmax (multinomial logistic regression) trained with mini-batch GD.
% Faster + lower-memory: avoids one-hot matrix.
% classW: 1xC class weights (optional). Toolbox-free.

if nargin < 8 || isempty(batch), batch = 4096; end
if nargin < 9 || isempty(classW), classW = ones(1,C); end

X = single(X);
y = uint16(y(:));
classW = single(classW(:)'); % 1xC

[N,D]=size(X);
W = zeros(D,C,'single');

for ep=1:epochs
    p=randperm(N);
    for s=1:batch:N
        e=min(N,s+batch-1);
        id = p(s:e);
        Xb = X(id,:);
        yb = y(id);                 % nb x 1

        Z = Xb * W;                 % nb x C
        P = softmaxStable(Z);       % nb x C

        % R = P - Y(onehot) without building onehot:
        R = P;
        nb = size(R,1);
        lin = sub2ind([nb C], (1:nb)', double(yb));
        R(lin) = R(lin) - 1;

        % Sample weights from true class
        w = classW(double(yb))';     % nb x 1
        R = R .* w;                 % weight residuals
        denom = max(1e-9, sum(w));

        G = (Xb' * R) / denom + l2*W;
        W = W - lr*G;
    end
end
end

function P=softmaxStable(Z)
% Numerically stable softmax (toolbox-free). Works with single/double.
mx=max(Z,[],2);
Z=bsxfun(@minus,Z,mx);
E=exp(Z);
s=sum(E,2);
s=max(s,1e-9);
P=bsxfun(@rdivide,E,s);
P = single(P);
end

function yhat=softmaxPredict(W,X)
[~,yhat]=max(softmaxStable(single(X)*single(W)),[],2);
end


%% ========================= Edge-aware smoothing =========================
function out = edgeAwareSmooth(lbl, edge, iters, thr)
C = double(max(lbl(:)));
out = lbl;
K = ones(3,3);
for t=1:iters
    counts=zeros([size(lbl) C]);
    for c=1:C
        m=double(out==c);
        counts(:,:,c)=conv2(m,K,'same');
    end
    [~,best]=max(counts,[],3);
    best=uint8(best);
    keep = edge > thr;      % protect edges
    out(~keep)=best(~keep); % smooth only low-edge areas
end
end

function out = edgeAwareSmoothProb(P, edge, iters, thr, alpha, roadKeepProb, buildKeepProb, confKeep)
% Edge-aware smoothing on PROBABILITY maps (toolbox-free).
% P: HxWxC probability maps. Smoothing is applied only where edge <= thr.
[H,W,C]=size(P);
outP=P;
if nargin < 5 || isempty(alpha), alpha = ones(1,C); end
if nargin < 6 || isempty(roadKeepProb), roadKeepProb = 0.0; end
if nargin < 7 || isempty(buildKeepProb), buildKeepProb = 0.0; end
if nargin < 8 || isempty(confKeep), confKeep = 1.1; end  % >1 disables
alpha = reshape(alpha,1,1,[]);
K = single(ones(3,3)/9);

for t=1:iters
    sm=outP;
    for c=1:C
        sm(:,:,c)=conv2(outP(:,:,c),K,'same');
    end

    mask = edge <= thr; % smooth only low-edge areas
% Do not smooth very confident pixels (any class)
if confKeep <= 1
    mxP = max(outP,[],3);
    mask = mask & (mxP < confKeep);
end
% Protect confident road pixels from being blurred away
if C >= 3 && roadKeepProb > 0
    mask = mask & ~(outP(:,:,3) >= roadKeepProb);
end
% Protect confident building pixels as well
if C >= 1 && buildKeepProb > 0
    mask = mask & ~(outP(:,:,1) >= buildKeepProb);
end
for c=1:C
    a = alpha(:,:,c);
    tmp = outP(:,:,c);
    smc = sm(:,:,c);
    % class-specific smoothing strength
    tmp(mask) = (1-a).*tmp(mask) + a.*smc(mask);
    outP(:,:,c) = tmp;
end

    % renormalise
    s=sum(outP,3);
    s=max(s,1e-9);
    outP=outP./repmat(s,1,1,C);
end

[~,out]=max(outP,[],3);
out=uint8(out);
end

%% ========================= Eval + Qual =========================
function [Cmat, acc, macroF1, mIoU] = evalA3(pairs, idxList, classRGB, scale, W, mu, sd, logitBias, iters, thr, alpha, roadKeepProb, buildKeepProb, confKeep, evalBatch)
% Evaluate pixel-wise classifier with probability smoothing.
% Memory-safe: computes per-pixel probabilities in chunks.
if nargin < 16 || isempty(evalBatch), evalBatch = 200000; end
if nargin < 13 || isempty(buildKeepProb), buildKeepProb = 0.0; end
if nargin < 14 || isempty(confKeep), confKeep = 1.1; end
if nargin < 12 || isempty(buildKeepProb), buildKeepProb = 0.0; end
if nargin < 13 || isempty(confKeep), confKeep = 1.1; end

C=size(classRGB,1);
Cmat=zeros(C,C);
tp=zeros(C,1); fp=zeros(C,1); fn=zeros(C,1);
total=0; correct=0;

W = single(W); mu = single(mu); sd = single(sd);

for ii=1:numel(idxList)
    p=pairs(idxList(ii));
    I=imread(p.imgPath); M=imread(p.mskPath);
    if size(I,3)==1, I=repmat(I,[1 1 3]); end
    if size(M,3)==1, M=repmat(M,[1 1 3]); end
    if scale~=1, I=resizeNN(I,scale); M=resizeNN(M,scale); end



    maps = precomputeMaps(I);
    gt=maskToIdx(M,classRGB);
    valid=gt(:)>0;
    ytrue=double(gt(valid));

    [H,Wd]=size(gt);
    N = numel(gt);

    % Preallocate probability storage (single)
    Pflat = zeros(N, C, 'single');
    pred0 = zeros(N, 1, 'uint8');

    % Chunked inference over pixels
    s=1;
    while s<=N
        e=min(N, s+evalBatch-1);
        lin = (s:e)';  % linear pixel indices
        Fx = pixelFeatMaps(maps, lin);
        X  = standardizeApply(Fx, mu, sd);
        X  = [X ones(size(X,1),1,'single')]; % bias
        Z  = X * W;                          % chunk x C
        if ~isempty(logitBias)
            Z = bsxfun(@plus, Z, reshape(single(logitBias),1,[]));
        end
        P  = softmaxStable(Z);              % chunk x C
        Pflat(lin,:) = P;
        [~,pp] = max(P,[],2);
        pred0(lin) = uint8(pp);
        s = e+1;
    end

    % Build Pmap for smoothing
    Pmap=zeros(H,Wd,C,'single');
    for c=1:C
        Pmap(:,:,c)=reshape(Pflat(:,c),[H Wd]);
    end
    % Edge map (re-use precomputed Sobel magnitude)
    edge = maps.edge;

    pred=edgeAwareSmoothProb(Pmap,edge,iters,thr,alpha,roadKeepProb,buildKeepProb,confKeep);
    ypred=double(pred(valid));

    for k=1:numel(ytrue)
        Cmat(ytrue(k),ypred(k))=Cmat(ytrue(k),ypred(k))+1;
    end
    total=total+numel(ytrue);
    correct=correct+sum(ytrue==ypred);

    for c=1:C
        tp(c)=tp(c)+sum((ytrue==c)&(ypred==c));
        fp(c)=fp(c)+sum((ytrue~=c)&(ypred==c));
        fn(c)=fn(c)+sum((ytrue==c)&(ypred~=c));
    end
end

acc=correct/max(1,total);
prec=tp./max(1,tp+fp);
rec =tp./max(1,tp+fn);
f1  =(2*prec.*rec)./max(1e-9,prec+rec);
macroF1=mean(f1);
iou=tp./max(1,tp+fp+fn);
mIoU=mean(iou);
end

function saveQualA3(pairs, idxList, classRGB, classNames, scale, W, mu, sd, logitBias, iters, thr, alpha, roadKeepProb, buildKeepProb, confKeep, outDir, evalBatch)
% Save qualitative examples (Original | GT | Pred raw | Pred smoothed | Error overlay)
take=min(3,numel(idxList));
sel=idxList(randperm(numel(idxList),take));
C=size(classRGB,1);

W = single(W); mu = single(mu); sd = single(sd);
if nargin < 15 || isempty(evalBatch), evalBatch = 200000; end

for t=1:take
    p=pairs(sel(t));
    I0=imread(p.imgPath); M0=imread(p.mskPath);
    if size(I0,3)==1, I0=repmat(I0,[1 1 3]); end
    if size(M0,3)==1, M0=repmat(M0,[1 1 3]); end
    I=I0; M=M0;
    if scale~=1, I=resizeNN(I,scale); M=resizeNN(M,scale); end

    maps = precomputeMaps(I);
    gt=maskToIdx(M,classRGB);

    [H,Wd]=size(gt);
    Npix = H*Wd;

    % Predict probabilities in chunks
    Pvec = zeros(Npix, C, 'single');
    for s = 1:evalBatch:Npix
        e = min(Npix, s+evalBatch-1);
        lin = (s:e)';

        Xraw = pixelFeatMaps(maps, lin);
        Xall = standardizeApply(Xraw, mu, sd);
        Xall = [Xall ones(size(Xall,1),1,'single')]; % bias

        Z = Xall*W;
        if ~isempty(logitBias)
            Z = bsxfun(@plus, Z, reshape(single(logitBias),1,[]));
        end
        Pvec(lin,:) = softmaxStable(Z);
    end

    [~, pred0] = max(Pvec, [], 2);
    pred0 = uint8(reshape(pred0, [H Wd]));

    Pmap = zeros(H, Wd, C, 'single');
    for c=1:C
        Pmap(:,:,c) = reshape(Pvec(:,c), [H Wd]);
    end

    edge = maps.edge;
    pred = edgeAwareSmoothProb(Pmap,edge,iters,thr,alpha,roadKeepProb,buildKeepProb,confKeep);

    gtRGB=idxToRGB(gt,classRGB);
    pr0RGB=idxToRGB(pred0,classRGB);
    prRGB=idxToRGB(pred,classRGB);

    err=(gt>0)&(pred~=gt);
    overlay=I; overlay(:,:,1)=uint8(min(255,double(overlay(:,:,1))+140*double(err)));

    fig=figure('Visible','off');
    subplot(1,5,1); showRGB(I); title('Original');
    subplot(1,5,2); showRGB(gtRGB); title('GT');
    subplot(1,5,3); showRGB(pr0RGB); title('Pred raw');
    subplot(1,5,4); showRGB(prRGB); title('Pred smoothed');
    subplot(1,5,5); showRGB(overlay); title('Error (red)');
    saveas(fig, fullfile(outDir,sprintf('qual_A3_%04d.png',sel(t))));
    close(fig);
end
saveLegend(classNames,classRGB,fullfile(outDir,'class_legend.png'));
end

%% ========================= Shared Helpers (no toolbox) ========================= (no toolbox) =========================
function [imgDir,mskDir]=ensureDataset(zipTag,zipLatest,dataRoot,imgDir,mskDir)
if exist(imgDir,'dir') && exist(mskDir,'dir'), return; end
if ~exist(dataRoot,'dir'), mkdir(dataRoot); end
zipPath=fullfile(dataRoot,'dataset.zip');
fprintf('\n[DATA] Downloading dataset.zip ...\n');
ok=tryDownload(zipTag,zipPath);
if ~ok
    fprintf('[DATA] Tagged failed. Trying latest...\n');
    ok=tryDownload(zipLatest,zipPath);
end
if ~ok, error('Download failed.'); end
unzip(zipPath,dataRoot);
if ~(exist(imgDir,'dir') && exist(mskDir,'dir'))
    [imgDir,mskDir]=findImgMaskFolders(dataRoot);
    if isempty(imgDir)||isempty(mskDir), error('images/masks not found after unzip.'); end
end
end

function ok=tryDownload(url,outFile)
ok=false;
try
    if exist('websave','file')==2
        websave(outFile,url);
    else
        urlwrite(url,outFile); %#ok<URLWR>
    end
    ok=true;
catch
    ok=false;
end
end

function [imgFolder,mskFolder]=findImgMaskFolders(rootDir)
imgFolder=''; mskFolder=''; stack={rootDir};
while ~isempty(stack)
    d=stack{end}; stack(end)=[];
    L=dir(d);
    for i=1:numel(L)
        if ~L(i).isdir, continue; end
        nm=L(i).name;
        if strcmp(nm,'.')||strcmp(nm,'..'), continue; end
        fp=fullfile(d,nm);
        stack{end+1}=fp; %#ok<AGROW>
        lname=lower(nm);
        if (~isempty(strfind(lname,'images'))||~isempty(strfind(lname,'image'))) && hasImages(fp), imgFolder=fp; end %#ok<STREMP>
        if (~isempty(strfind(lname,'masks'))||~isempty(strfind(lname,'mask')))  && hasImages(fp), mskFolder=fp; end %#ok<STREMP>
        if ~isempty(imgFolder)&&~isempty(mskFolder), return; end
    end
end
end

function tf=hasImages(folderPath)
exts={'.png','.jpg','.jpeg','.tif','.tiff'};
tf=false; L=dir(folderPath);
for i=1:numel(L)
    if L(i).isdir, continue; end
    [~,~,e]=fileparts(L(i).name);
    if any(strcmpi(e,exts)), tf=true; return; end
end
end

function pairs=matchPairs(imgDir,mskDir)
imgFiles=listImgs(imgDir); mskFiles=listImgs(mskDir);
mp=containers.Map;
for i=1:numel(mskFiles)
    [~,n,~]=fileparts(mskFiles{i});
    id=firstDigits(n);
    if isempty(id), continue; end
    if ~isKey(mp,id), mp(id)=mskFiles{i}; end
end
pairs=struct('imgPath',{},'mskPath',{});
for i=1:numel(imgFiles)
    [~,n,~]=fileparts(imgFiles{i});
    id=firstDigits(n);
    if isKey(mp,id)
        pairs(end+1).imgPath=imgFiles{i}; %#ok<AGROW>
        pairs(end).mskPath=mp(id);
    end
end
end

function files=listImgs(rootDir)
exts={'.png','.jpg','.jpeg','.tif','.tiff'};
D=dir(rootDir); files={};
for i=1:numel(D)
    if D(i).isdir, continue; end
    [~,~,e]=fileparts(D(i).name);
    if any(strcmpi(e,exts)), files{end+1}=fullfile(rootDir,D(i).name); %#ok<AGROW>
    end
end
end

function id=firstDigits(name)
tok=regexp(lower(name),'\d+','match');
if isempty(tok), id=''; else id=tok{1}; end
end

function folds=makeFolds(n,k,seed)
rng(seed); idx=randperm(n);
folds=cell(k,1);
for i=1:n
    f=mod(i-1,k)+1;
    folds{f}(end+1)=idx(i); %#ok<AGROW>
end
end

function J=resizeNN(I,scale)
if scale==1, J=I; return; end
[H,W,~]=size(I);
newH=max(1,round(H*scale)); newW=max(1,round(W*scale));
rr=round(linspace(1,H,newH)); cc=round(linspace(1,W,newW));
rr(rr<1)=1; rr(rr>H)=H; cc(cc<1)=1; cc(cc>W)=W;
J=I(rr,cc,:);
end

function gt=maskToIdx(M,classRGB)
[H,W,~]=size(M);
gt=zeros(H,W,'uint8');
for c=1:size(classRGB,1)
    r=classRGB(c,1); g=classRGB(c,2); b=classRGB(c,3);
    m=(M(:,:,1)==r)&(M(:,:,2)==g)&(M(:,:,3)==b);
    gt(m)=uint8(c);
end
end

function rgb=idxToRGB(idx,classRGB)
[H,W]=size(idx);
rgb=zeros(H,W,3,'uint8');
for c=1:size(classRGB,1)
    m=(idx==c);
    rgb(:,:,1)=rgb(:,:,1)+uint8(m)*classRGB(c,1);
    rgb(:,:,2)=rgb(:,:,2)+uint8(m)*classRGB(c,2);
    rgb(:,:,3)=rgb(:,:,3)+uint8(m)*classRGB(c,3);
end
end

function showRGB(I)
image(I); axis image off;
end

function rgb=hex2rgb(h)
h=char(h);
rgb=[hex2dec(h(1:2)) hex2dec(h(3:4)) hex2dec(h(5:6))];
end

function g=sobelMag(gray)
Kx=[1 0 -1;2 0 -2;1 0 -1]; Ky=Kx';
gx=conv2(gray,Kx,'same'); gy=conv2(gray,Ky,'same');
g=sqrt(gx.^2+gy.^2);
mx=max(g(:)); if mx>0, g=g./mx; end
end

function s=sigmoid(x)
% Stable sigmoid with clamping to prevent overflow and reduce memory.
x = max(min(x, 50), -50);
s = 1./(1+exp(-x));
end
function [Xn,mu,sd]=standardizeFit(X)
% Fit standardisation parameters on TRAINING data only.
X = single(X);
mu = single(mean(X,1));
sd = single(std(X,0,1)); 
sd(sd==0)=1;
Xn = bsxfun(@rdivide, bsxfun(@minus, X, mu), sd);
end

function Xn=standardizeApply(X,mu,sd)
% Apply previously fitted standardisation parameters.
X = single(X); mu = single(mu); sd = single(sd);
sd(sd==0)=1;
Xn = bsxfun(@rdivide, bsxfun(@minus, X, mu), sd);
end

function Xn=zscoreLike(X)
% Backward-compatible helper (per-call z-score). Prefer standardizeFit/Apply.
mu=mean(X,1); sd=std(X,0,1); sd(sd==0)=1;
Xn=(X-repmat(mu,size(X,1),1))./repmat(sd,size(X,1),1);
end

function maps = precomputeMaps(I)
% Precompute full-image feature maps ONCE per image.
% This is the main speed-up vs V3 (no repeated conv2 per chunk / per class).

I = single(I);
maps.I = I; %#ok<STRNU> % keep for debug (not required)
maps.R = I(:,:,1); maps.G = I(:,:,2); maps.B = I(:,:,3);

% Grayscale
gray = 0.2989*maps.R + 0.5870*maps.G + 0.1140*maps.B;
maps.gray = gray;

% Sobel gradients + magnitude (also used as edge map for smoothing)
Kx = single([1 0 -1;2 0 -2;1 0 -1]);
Ky = Kx';
gx = conv2(gray,Kx,'same');
gy = conv2(gray,Ky,'same');

gmag = sqrt(gx.^2 + gy.^2);
mx = max(gmag(:)); if mx>0, gmag = gmag./mx; end
maps.gmag = gmag;
maps.edge = gmag; % reuse (already normalised)

% Local mean/variance (5x5 box)
K5 = single(ones(5,5)/25);
gmu  = conv2(gray, K5, 'same');
gmu2 = conv2(gray.^2, K5, 'same');
gvar = max(0, gmu2 - gmu.^2);
maps.gmu = gmu;
maps.gvar = gvar;
% Local std (contrast)
gstd = sqrt(max(gvar,0));
maps.gstd = gstd;
mxs = max(gstd(:)); if mxs>0, maps.gstdN = gstd./mxs; else, maps.gstdN = zeros(size(gstd),'single'); end

% Multi-scale (11x11) mean/variance for better Land vs Building separation
K11 = single(ones(11,11)/121);
gmu11  = conv2(gray, K11, 'same');
gmu2_11 = conv2(gray.^2, K11, 'same');
gvar11 = max(0, gmu2_11 - gmu11.^2);
gstd11 = sqrt(max(gvar11,0));
mxs11 = max(gstd11(:)); 
if mxs11>0, maps.gstdN11 = gstd11./mxs11; else, maps.gstdN11 = zeros(size(gstd11),'single'); end
maps.edgeMean11 = conv2(gmag, K11, 'same');

% Local skewness of gray (5x5) using raw moments
gmu3 = conv2(gray.^3, K5, 'same');
mu3c = gmu3 - 3*gmu.*gmu2 + 2*(gmu.^3);
skew = mu3c ./ ( (gvar + 1e-6).^(1.5) );
maps.skew = skew;

% Local edge density (mean gradient magnitude)
maps.edgeMean = conv2(gmag, K5, 'same');

% Laplacian magnitude
Kl = single([0 -1 0; -1 4 -1; 0 -1 0]);
maps.lap = abs(conv2(gray, Kl, 'same'));
% Local mean Laplacian (texture density)
maps.lapMean = conv2(maps.lap, K5, 'same');
% Local Laplacian variance (texture contrast)
lmu2 = conv2((maps.lap).^2, K5, 'same');
lvar = max(0, lmu2 - maps.lapMean.^2);
maps.lapVar = lvar;
mxlv = max(lvar(:)); if mxlv>0, maps.lapVarN = lvar./mxlv; else, maps.lapVarN = zeros(size(lvar),'single'); end
% Multi-scale Laplacian variance (11x11)
lapMean11 = conv2(maps.lap, K11, 'same');
lap2_11 = conv2((maps.lap).^2, K11, 'same');
lapVar11 = max(0, lap2_11 - lapMean11.^2);
mxlv11 = max(lapVar11(:)); 
if mxlv11>0, maps.lapVarN11 = lapVar11./mxlv11; else, maps.lapVarN11 = zeros(size(lapVar11),'single'); end
mxl = max(maps.lap(:)); if mxl>0, maps.lapN = maps.lap./mxl; else, maps.lapN = zeros(size(maps.lap),'single'); end

% Structure tensor coherence + orientation (7x7 window)
K7  = single(ones(7,7)/49);
Jxx = conv2(gx.^2, K7, 'same');
Jyy = conv2(gy.^2, K7, 'same');
Jxy = conv2(gx.*gy, K7, 'same');

coh = sqrt((Jxx-Jyy).^2 + 4*(Jxy.^2)) ./ (Jxx + Jyy + 1e-6);
theta = 0.5*atan2(2*Jxy, (Jxx - Jyy) + 1e-6);

maps.coh  = coh;
maps.cos2 = cos(2*theta);
maps.sin2 = sin(2*theta);
end

function F = pixelFeatMaps(maps, linIdx)
% Fast per-pixel features from precomputed maps (toolbox-free).
% NOTE: Features are returned UNNORMALISED. Use standardizeFit/Apply.

[H,W,~] = size(maps.I);
[r,c] = ind2sub([H W], linIdx);

R = maps.R; G = maps.G; B = maps.B;
rv = R(linIdx); gv = G(linIdx); bv = B(linIdx);

% Color indices
exg  = 2*gv - rv - bv;
vari = (gv-rv)./(gv+rv-bv+1e-6);
blue = bv./(rv+gv+bv+1e-6);

% Normalised RGB
sRGB = rv+gv+bv+1e-6;
rN = rv./sRGB; gN = gv./sRGB; bN = bv./sRGB;
% Pairwise chromatic contrasts (toolbox-free)
rg = (rv-gv)./(rv+gv+1e-6);
gb = (gv-bv)./(gv+bv+1e-6);
br = (bv-rv)./(bv+rv+1e-6);

gmv   = maps.gmag(linIdx);
gmuv  = maps.gmu(linIdx);
gvarv = maps.gvar(linIdx);
gstdv = sqrt(max(gvarv,0));
gstdNv = maps.gstdN(linIdx);
lapNv  = maps.lapN(linIdx);
lapVarNv = maps.lapVarN(linIdx);
lapv  = maps.lap(linIdx);
lapMv = maps.lapMean(linIdx);
skewv = maps.skew(linIdx);
edmv  = maps.edgeMean(linIdx);
edm11 = maps.edgeMean11(linIdx);
gstdN11 = maps.gstdN11(linIdx);
lapVarN11 = maps.lapVarN11(linIdx);

% Position
x = single(c)./max(1,W);
y = single(r)./max(1,H);

% Lightweight heuristic "priors"
vegP  = sigmoid(0.04*exg + 2.0*vari);
watP  = sigmoid(3.0*(blue-0.33) - 3.0*gmv);
bright = (rv+gv+bv)/3.0;
roadP = sigmoid(0.01*(bright-120) - 2.2*abs(vari) + 1.8*gmv + 0.8*edmv);
builP = sigmoid(3.0*edmv + 1.8*lapVarNv + 0.8*gstdNv + 1.0*gmv - 2.0*vegP - 1.2*watP - 0.8*abs(vari));

% Structure tensor coherence/orientation
cohv  = maps.coh(linIdx);
cos2v = maps.cos2(linIdx);
sin2v = maps.sin2(linIdx);

% HSV-ish cues
mxv = max([rv gv bv],[],2);
mnv = min([rv gv bv],[],2);
satv = (mxv - mnv)./(mxv + 1e-6);
valv = mxv/255.0;

% Roadness cue (coherent + edgy). gmv already in [0,1].
linev = cohv .* gmv;

F = [rv gv bv exg vari blue gmv x y ...
     vegP watP roadP builP gmuv gvarv gstdv lapv lapMv ...
     rN gN bN rg gb br cohv cos2v sin2v satv valv linev ...
     skewv edmv edm11 gstdNv gstdN11 lapNv lapVarNv lapVarN11];
end

% Backward-compat wrapper (kept in case other code calls pixelFeat(I,linIdx))
function F = pixelFeat(I, linIdx)
maps = precomputeMaps(I);
F = pixelFeatMaps(maps, linIdx);
end

function [X,y]=samplePixels(pairs,idxList,classRGB,scale,nPerClass,maxPerImage)
C=size(classRGB,1);
X=[]; y=[];
for ii=1:numel(idxList)
    p=pairs(idxList(ii));
    I=imread(p.imgPath); M=imread(p.mskPath);
    if size(I,3)==1, I=repmat(I,[1 1 3]); end
    if size(M,3)==1, M=repmat(M,[1 1 3]); end
    if scale~=1, I=resizeNN(I,scale); M=resizeNN(M,scale); end
    maps = precomputeMaps(I);
    gt=maskToIdx(M,classRGB);
    [H,W,~]=size(I); cap=min(maxPerImage,H*W);
    for c=1:C
        idx=find(gt(:)==c);
        if isempty(idx), continue; end
        if numel(nPerClass)==1
            take=min(nPerClass,numel(idx));
        else
            take=min(nPerClass(c),numel(idx));
        end
        sel=idx(randperm(numel(idx),take));
        if numel(sel)>cap, sel=sel(randperm(numel(sel),cap)); end
        Fx=pixelFeatMaps(maps,sel);
        X=[X;Fx]; %#ok<AGROW>
        y=[y;c*ones(size(Fx,1),1)]; %#ok<AGROW>
    end
end
p=randperm(size(X,1)); X=X(p,:); y=y(p);
end

function plotConfNorm(C,classNames,outPath,titleTxt)
Cn=C./repmat(max(1,sum(C,2)),1,size(C,2));
fig=figure('Visible','off');
imagesc(Cn); axis image; colorbar;
set(gca,'XTick',1:numel(classNames),'XTickLabel',classNames);
set(gca,'YTick',1:numel(classNames),'YTickLabel',classNames);
xlabel('Pred'); ylabel('True'); title(titleTxt);
for i=1:size(Cn,1)
    for j=1:size(Cn,2)
        text(j,i,sprintf('%.2f',Cn(i,j)),'HorizontalAlignment','center');
    end
end
saveas(fig,outPath); close(fig);
end

function saveLegend(classNames,classRGB,outPath)
n=numel(classNames);
img=zeros(40*n,280,3,'uint8');
for i=1:n
    r0=(i-1)*40+1; r1=r0+39;
    img(r0:r1,1:40,1)=classRGB(i,1);
    img(r0:r1,1:40,2)=classRGB(i,2);
    img(r0:r1,1:40,3)=classRGB(i,3);
end
fig=figure('Visible','off');
showRGB(img); hold on;
for i=1:n
    text(55,(i-1)*40+25,classNames{i},'Color','w','FontWeight','bold','FontSize',12);
end
hold off; saveas(fig,outPath); close(fig);
end
