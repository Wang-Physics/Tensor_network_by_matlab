function [A,sWeight,B,Cut_error,Ob_keep,Ob_Densi,Ob_Xminus] = do2TDVP_MPO_Gkk(A,sWeight,ML,M,MR,Band,OPTS,MPOKL,MPOKR)
[Inter,Xminus,Number] = Calculate_H_Operator(Band.chid);

Nsites = length(A);%Lattice number
if strcmp(OPTS.Dev,'GPU single')
    for i=1:Nsites
        A{i}=gpuArray(single(A{i}));M{i}=gpuArray(single(M{i}));
        ML=gpuArray(single(ML));MR=gpuArray(single(MR));
        sWeight{i}=gpuArray(single(sWeight{i}));
        Inter=gpuArray(single(Inter));
        Xminus=gpuArray(single(Xminus));
        Number=gpuArray(single(Number));
        MPOKL{i}=gpuArray(single(MPOKL{i}));
        MPOKR{i}=gpuArray(single(MPOKR{i}));
    end
elseif strcmp(OPTS.Dev,'GPU double')
    for i=1:Nsites
        A{i}=gpuArray(A{i});M{i}=gpuArray(M{i});
        ML=gpuArray(ML);MR=gpuArray(MR);
        sWeight{i}=gpuArray(sWeight{i});
        Inter=gpuArray(Inter);
        Xminus=gpuArray(Xminus);
        Number=gpuArray(Number);
        MPOKL{i}=gpuArray(MPOKL{i});
        MPOKR{i}=gpuArray(MPOKR{i});
    end
end
chid_allA=zeros(Nsites,1);band_chi_max=zeros(Nsites-1,1);
for p = 1:Nsites
    chid_allA(p)=size(A{p},2);
end
for p = 2:Nsites
    band_chi_max(p-1)=min(prod(chid_allA(1:p-1),'all'),prod(chid_allA(p:end),'all'));
end
A_old=A;sWeight_old=sWeight;
if strcmp(OPTS.AppleMethod,'DM')
    [A,error,Result] = Apply_MPO_DensityM(A,sWeight,Nsites,MPOKL,MPOKR,MR,band_chi_max,Band.chimax);
elseif  strcmp(OPTS.AppleMethod,'Zipup')
    [A,error,Result] = Apply_MPO_Zipup(A,sWeight,Nsites,MPOKL,MPOKR,MR,band_chi_max,Band.chimax);
end
%%%%% left-to-right 'warmup', put MPS in right orthogonal form
L{1} = ML; R{Nsites} = MR;
for p = 1:Nsites - 1
    chil = size(A{p},1); chir = size(A{p},3); chid = size(A{p},2);
    [qtemp,rtemp] = qr(reshape(A{p},[chil*chid,chir]),0);
    A{p} = reshape(qtemp,[chil,chid,chir]);
    A{p+1} = ncon({rtemp,A{p+1}},{[-1,1],[1,-2,-3]})/norm(rtemp(:));
    L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,-3],[1,3,-2]});
end
chil = size(A{Nsites},1);chid = size(A{Nsites},2); chir = size(A{Nsites},3);
[qtemp,stemp] = qr(reshape(A{Nsites},[chil*chid,chir]),0);
A{Nsites} = reshape(qtemp,[chil,chid,chir]);
sWeight{Nsites+1} = stemp./sqrt(trace(stemp*stemp'));
W{Nsites} = reshape(qtemp*sWeight{Nsites+1},[chil,chid,chir]);

%initial state and spin flip
Ob_keep=zeros(OPTS.numsweeps+1,1);
Ob_Densi=zeros(OPTS.numsweeps,Nsites);
Ob_Xminus=zeros(OPTS.numsweeps,Nsites);
Cut_error=zeros(OPTS.numsweeps,1);
chimax=max(size(A{floor(Nsites/2)}));
Ob_keep(1) = sqrt(Result)*Calculate_innerP(ML,A,sWeight,A_old,sWeight_old,Nsites,MPOKL,MR);
fprintf('Initial state:CutEr:%2.2d, GK0:%6.6d, K0:%6.6d\n',error,Result,Ob_keep(1));
%%% Main program
for k = 1:OPTS.numsweeps
    for l=1:OPTS.midsweeps
        error=0;Mode_New=1;
        %%%%%% time_update
        %%%%%% Optimization sweep: right-to-left
        for p = Nsites-1:-1:1
            %%%%% two-site update
            chil = size(A{p},1); chir = size(W{p+1},3); chid1 = size(A{p},2); chid2 = size(W{p+1},2);
            Length=chil*chid1*chid2*chir;
            psi_t = reshape(ncon({A{p},W{p+1}},{[-1,-2,1],[1,-3,-4]}),[Length,1]);
            %%%%% Use Krylov method to update
            [psi_t] = Evol_Arnoldi(psi_t,min(OPTS.krydim,Length),-0.5j*OPTS.tau,@doApply_twosite,{L{p},M{p},M{p+1},R{p+1}});
            [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chid1,chid2*chir]),'econ');
            chitemp = min(min(size(stemp)),chimax);
            A{p} = reshape(utemp(:,1:chitemp),[chil,chid1,chitemp]);
            Mode0=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));Mode_all=sqrt(sum(diag(stemp).^2));
            error=error+abs(Mode_all-Mode0)/Mode_all;
            Mode_New=Mode_New*Mode0;
            sWeight{p+1} = stemp(1:chitemp,1:chitemp)./Mode0;
            W{p}= ncon({A{p},sWeight{p+1}},{[-1,-2,1],[1,-3]});
            B{p+1} = reshape(vtemp(:,1:chitemp)',[chitemp,chid2,chir]);
                
            %%%%% new block Hamiltonian MPO
            R{p} = ncon({M{p+1},R{p+1},B{p+1},conj(B{p+1})},{[-1,2,3,5],[2,1,4],[-3,5,4],[-2,3,1]});
    
            if p~=1
                chil = size(W{p},1); chir = size(W{p},3); chid = size(W{p},2);
                Length=chil*chid*chir;
                psi_t = reshape(W{p},[Length,1]);
                %%%%% Use Krylov method to update
                [psi_t] = Evol_Arnoldi(psi_t,min(OPTS.krydim,Length),0.5j*OPTS.tau,@doApply_onesite,{L{p},M{p},R{p}});
                W{p} = reshape(psi_t,[chil,chid,chir]);
            end
        end
        
        %%%%%% left boundary tensor
        chil = size(W{1},1);chid = size(W{1},2); chir = size(W{1},3);
        [utemp,stemp,vtemp] = svd(reshape(W{1},[chil,chid*chir]),'econ');
        B{1} = reshape(vtemp',[chil,chid,chir]);
        Mode0=sqrt(trace(stemp.^2));
        Mode_New=Mode_New*Mode0;
        sWeight{1} = utemp*stemp./Mode0;
        
        %%%%%% Optimization sweep: left-to-right
        for p = 1:Nsites-1
            %%%%% two-site update
            chil = size(W{p},1); chir = size(B{p+1},3); chid1 = size(W{p},2); chid2 = size(B{p+1},2);
            Length=chil*chid1*chid2*chir;
            psi_t = reshape(ncon({W{p},B{p+1}},{[-1,-2,1],[1,-3,-4]}),[Length,1]);
            %%%%% Use Krylov method to update
            [psi_t] = Evol_Arnoldi(psi_t,min(OPTS.krydim,Length),-0.5j*OPTS.tau,@doApply_twosite,{L{p},M{p},M{p+1},R{p+1}});
            [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chid1,chid2*chir]),'econ');
            chitemp = min(min(size(stemp)),chimax);
            A{p} = reshape(utemp(:,1:chitemp),[chil,chid1,chitemp]);
            Mode0=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));Mode_all=sqrt(sum(diag(stemp).^2));
            error=error+abs(Mode_all-Mode0)/Mode_all;
            sWeight{p+1} = stemp(1:chitemp,1:chitemp)./Mode0;
            B{p+1} = reshape(vtemp(:,1:chitemp)',[chitemp,chid2,chir]);
            W{p+1}= ncon({sWeight{p+1},B{p+1}},{[-1,1],[1,-2,-3]});
                
            %%%%% new block Hamiltonian
            L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,-3],[1,3,-2]});
    
            if p~=Nsites-1
                chil = size(W{p+1},1); chir = size(W{p+1},3); chid = size(W{p+1},2);
                Length=chil*chid*chir;
                psi_t = reshape(W{p+1},[Length,1]);
                %%%%% Use Krylov method to update
                [psi_t] = Evol_Arnoldi(psi_t,min(OPTS.krydim,Length),0.5j*OPTS.tau,@doApply_onesite,{L{p+1},M{p+1},R{p+1}});
                W{p+1} = reshape(psi_t,[chil,chid,chir]);
            end
        end
        
        %%%%%% right boundary tensor
        chil = size(W{Nsites},1); chid = size(W{Nsites},2); chir = size(W{Nsites},3);
        [utemp,stemp,vtemp] = svd(reshape(W{Nsites},[chil*chid,chir,1]),'econ');    
        A{Nsites} = reshape(utemp,[chil,chid,chir]);
        Mode0=sqrt(trace(stemp.^2));
        Mode_New=Mode_New*Mode0;
        sWeight{Nsites+1} = (stemp./Mode0)*vtemp';
        if error>1e-8
            chimax=min(chimax+Band.chi_step,Band.chimax);
        elseif error<1e-8
            chimax=max(chimax-Band.chi_step,Band.chimin);
        end
    end
    Ob_keep(k+1) =sqrt(Result)*Calculate_innerP(ML,A,sWeight,A_old,sWeight_old,Nsites,MPOKL,MR);
    Cut_error(k,1)=error;
    Ob_Xminus(k,:)=DMRG_OneSiteObservation(A,sWeight,Xminus);
    Ob_Densi(k,:)= DMRG_OneSiteObservation(A,sWeight,Number);
    fprintf('Sweep: %2.1d of %2.1d, CutEr:%2.2d, Mode:%6.6d, ReN:%6.6d, Band: %2.2d\n',k,OPTS.numsweeps,log10(error),Mode_New,...
        sum(Ob_Densi(k,:)),chimax);
end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function Result = Calculate_innerP(ML,A,sWeight,A0,sWeight0,Nsites,MPOKL,MR)
% applies the superblock MPO to the state
for p=1:Nsites
    ML=ncon({ML,MPOKL{p},A{p},conj(A0{p})},{[2,1,4],[2,-1,3,5],[4,5,-3],[1,3,-2]});
end
Result=ncon({ML,sWeight{Nsites+1},sWeight0{Nsites+1},MR},{[2,3,1],[1,4],[3,5],[2,5,4]});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [B,error,Result] = Apply_MPO_Zipup(A,sWeight,Nsites,MPOL,MPOR,MR,band_chi_max,chimax)
Result=1;
for p=1:Nsites
    Result=ncon({Result,MPOR{p},MPOL{p},A{p},conj(A{p})},{[1,3,5,7],[3,-2,4,2],[5,-3,6,4],[1,2,-1],[7,6,-4]});
end
Result=ncon({Result,sWeight{Nsites+1},sWeight{Nsites+1},MR,MR},{[1,3,5,7],[1,2],[7,6],[3,4,2],[5,6,4]});
error=0;
R= ncon({A{Nsites},MPOR{Nsites},sWeight{Nsites+1},MR},{[-1,1,2],[-2,4,-3,1],[2,3],[4,-4,3]});
for p = Nsites-1:-1:1
    %%%%% two-site update
    chil = size(A{p},1); chid1 = size(A{p},2);
    chiMl=size(MPOR{p},1); chid2 = size(R,3); chir = size(R,4); 
    psi_new = ncon({A{p},MPOR{p},R},{[-1,1,2],[-2,3,-3,1],[2,3,-4,-5]});
    [utemp,stemp,vtemp] = svd(reshape(psi_new,[chil*chiMl*chid1,chid2*chir]),'econ');
    chi_band=min(band_chi_max(p),chimax);
    chitemp = min(min(size(stemp)),chi_band);
    Mode0=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));Mode0_all=sqrt(sum(diag(stemp).^2));
    error=error+(Mode0_all-Mode0)/Mode0_all;
    sWeight{p+1} = stemp(1:chitemp,1:chitemp)./Mode0;
    B{p+1} = reshape(vtemp(:,1:chitemp)',[chitemp,chid2,chir]);
    %Calculate the right recursion tensor
    R = reshape(utemp(:,1:chitemp)*sWeight{p+1},[chil,chiMl,chid1,chitemp]);  
end
%%%%%% left boundary tensor
chil = size(A{1},1); chid = size(A{1},2); chir = size(A{1},3);
[utemp,stemp,vtemp] = svd(reshape(R,[chil,chid*chir]),'econ');
Mode0=sqrt(sum(diag(stemp).^2));
sWeight{1} = utemp*stemp./Mode0;
B{1} = reshape(sWeight{1}*vtemp',[chil,chid,chir]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [B,error,Result] = Apply_MPO_DensityM(A,sWeight,Nsites,MPOL,MPOR,MR,band_chi_max,chimax)
L{1}=1;
for p=1:Nsites
    L{p+1}=ncon({L{p},MPOR{p},MPOL{p},A{p},conj(A{p})},{[1,3,5,7],[3,-2,4,2],[5,-3,6,4],[1,2,-1],[7,6,-4]});
end
Result=ncon({L{Nsites+1},sWeight{Nsites+1},sWeight{Nsites+1},MR,MR},{[1,3,5,7],[1,2],[7,6],[3,4,2],[5,6,4]});
error=0;
R= ncon({sWeight{Nsites+1},MR},{[-1,1],[-2,-3,1]});
for p = Nsites:-1:2
    %%%%% two-site update
    chid1 = size(A{p},2);chid2 = size(R,3);
    psi_new = ncon({L{p},A{p},MPOR{p},MPOL{p},conj(A{p}),R,conj(R)},...
        {[1,3,4,6],[1,2,7],[3,8,-1,2],[4,9,5,-3],[6,5,10],[7,8,-2],[10,9,-4]});
    [u_m,diag_m] = eig(reshape(psi_new,[chid1*chid2,chid1*chid2]));
    chi_band=min(band_chi_max(p-1),chimax);
    chitemp = min(min(size(diag_m)),chi_band);
    [Y,I]=sort(-real(diag(diag_m)));
    Mode0=sqrt(sum(diag(diag_m(I(1:chitemp),I(1:chitemp))).^2));Mode0_all=sqrt(sum(diag(diag_m).^2));
    error=error+(Mode0_all-Mode0)/Mode0_all;
    B{p} = reshape(u_m(:,I(1:chitemp)),[chid1,chid2,chitemp]);
    %Calculate the right recursion tensor
    R = ncon({conj(B{p}),A{p},MPOR{p},R},{[4,5,-3],[-1,2,1],[-2,3,4,2],[1,3,5]});
    B{p} = permute(B{p},[3,1,2]);
end
%%%%%% left boundary tensor
R = ncon({MR,A{1},MPOR{1},R},{[3,-1,1],[1,2,4],[3,5,-2,2],[4,5,-3]});
chil = size(A{1},1); chid = size(A{1},2); chir = size(R,3);
[utemp,stemp,vtemp] = svd(reshape(R,[chil,chid*chir]),'econ');
Mode0=sqrt(sum(diag(stemp).^2));
sWeight{1} = utemp*stemp./Mode0;
B{1} = reshape(sWeight{1}*vtemp',[chil,chid,chir]);




%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function psi = doApply_twosite(psi,L,M1,M2,R)
% applies the superblock MPO to the state

psi = reshape(ncon({reshape(psi,[size(L,3),size(M1,4),size(M2,4),size(R,3)]),L,M1,M2,R},...
    {[1,3,5,7],[2,-1,1],[2,4,-2,3],[4,6,-3,5],[6,-4,7]}),[size(L,3)*size(M1,4)*size(M2,4)*size(R,3),1]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function psi = doApply_onesite(psi,L,M,R)
% applies the superblock MPO to the state
psi = reshape(ncon({reshape(psi,[size(L,3),size(M,4),size(R,3)]),L,M,R},...
    {[1,3,5],[2,-1,1],[2,4,-2,3],[4,-3,5]}),[size(L,2)*size(M,4)*size(R,2),1]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [psivec] = Evol_Arnoldi(psivec,krydim,dt,linFunct,functArgs)
% function for computing the smallest algebraic eigenvalue and eigenvector
% of the linear function 'linFunct' using a Lanczos method. Maximum
% iterations are specified by 'OPTS.maxit' and the dimension of Krylov
% space is specified by 'OPTS.krydim'. Input 'functArgs' is an array of
% 114514
% optional arguments passed to 'linFunct'.
if norm(psivec) == 0
    psivec = rand(length(psivec),1);
end
if strcmp(OPTS.Dev,'GPU single')
    psi = gpuArray(single(zeros(numel(psivec),OPTS.krydim+1)));
elseif strcmp(OPTS.Dev,'GPU double')
    psi = gpuArray(zeros(numel(psivec),OPTS.krydim+1));
else
    psi = zeros(numel(psivec),OPTS.krydim+1);
end
A = zeros(krydim+1,krydim);
%Calculate krylov subspace
psi(:,1) = psivec(:)/norm(psivec);
for p = 2:krydim+1
    psi0 = linFunct(psi(:,p-1),functArgs{(1:length(functArgs))});
    psi(:,p) = psi0;
    for g = 1:1:p-1
        A(g,p-1)=dt*dot(psi(:,g),psi0);
    end
    for g = 1:1:p-1
        h=dot(psi(:,g),psi(:,p));
        psi(:,p) = psi(:,p) - h*psi(:,g);
        psi(:,p) = psi(:,p)/max(norm(psi(:,p)),1e-16);
    end
    A(p,p-1)=dt*dot(psi(:,p),psi0);
end

U_t=expm(A(1:krydim,1:krydim));
Psi_t=U_t(:,1)*norm(psivec);
psivec = psi(:,1:krydim)*Psi_t;

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [psivec] = Evol_Lanczos(psivec,krydim,dt,linFunct,functArgs)
% function for computing the smallest algebraic eigenvalue and eigenvector
% of the linear function 'linFunct' using a Lanczos method. Maximum
% iterations are specified by 'OPTS.maxit' and the dimension of Krylov
% space is specified by 'OPTS.krydim'. Input 'functArgs' is an array of
% optional arguments passed to 'linFunct'.

if norm(psivec) == 0
    psivec = rand(length(psivec),1);
end
if strcmp(OPTS.Dev,'GPU single')
    psi = gpuArray(single(zeros(numel(psivec),OPTS.krydim+1)));
elseif strcmp(OPTS.Dev,'GPU double')
    psi = gpuArray(zeros(numel(psivec),OPTS.krydim+1));
else
    psi = zeros(numel(psivec),OPTS.krydim+1);
end
A = zeros(krydim,krydim);

psi(:,1) = psivec(:)/norm(psivec);
for p = 2:krydim+1
    psi(:,p) = linFunct(psi(:,p-1),functArgs{(1:length(functArgs))});
    for g = 1:1:p-1
        A(p-1,g) = dt*dot(psi(:,p),psi(:,g));
        A(g,p-1) = dt*conj(A(p-1,g));
    end
    for g = 1:1:p-1
        psi(:,p) = psi(:,p) - dot(psi(:,g),psi(:,p))*psi(:,g);
        psi(:,p) = psi(:,p)/max(norm(psi(:,p)),1e-16);
    end
end

U_t=expm(A(1:krydim,1:krydim));
Psi_t=U_t(:,1)*norm(psivec);
psivec = psi(:,1:krydim)*Psi_t;