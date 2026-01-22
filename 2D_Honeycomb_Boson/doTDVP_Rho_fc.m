function [A,sWeight,Observe,OPTS] = doTDVP_Rho_fc(A,M,MN,OPTS,Structure,initil)
%%%%%%%%%%%%%%%%%%%%%%%%%%
%^^ <->This program apply TDVP method for thermal MPO (tanTRG:Qiaoyi li ..., PHYSICAL REVIEW LETTERS 130, 226502 (2023))
%index order
%  __3    3__
%L=|_1  R=1_|
%  |_2    2_|
% 
%A=1_______4  B=1_______4
%     | |          | |
%     2 3          2 3
%
%      4
%M=  1-|-2
%      3
%
%%%%%%%%%%%%%%%%%%%%%%%%%%
Nsites = length(A);
if strcmp(OPTS.Dev,'CPU')
elseif strcmp(OPTS.Dev,'GPU double')
    for i=1:length(A)
        A{i}=double(A{i});
        M{i}=double(M{i});MN{i}=double(MN{i});
        OPTS.Oper{1}=double(OPTS.Oper{1});OPTS.Oper{2}=double(OPTS.Oper{2});
    end
elseif strcmp(OPTS.Dev,'GPU single')
    for i=1:length(A)
        A{i}=single(A{i});
        M{i}=single(M{i});MN{i}=single(MN{i});
        OPTS.Oper{1}=single(OPTS.Oper{1});OPTS.Oper{2}=single(OPTS.Oper{2});
    end
else
    'Warning: no define cpu-gpu'
end
%%% Main program
%%%%%%%%%%%%%%%%%%%%%%%%% Set filling number
if initil==1
    mu=log(1/OPTS.filling-1)/2;
    gate=expm(-mu*OPTS.Oper{2});
    for p = 1:Nsites
        A{p} = ncon({gate,A{p}},{[-2,1],[-1,1,-3,-4]});
    end
end
%%% Main program
%%%%%%%%%%%%%%%%%%%%%%%%%
[A,L,LN,Mode_A]=warm_up(A,M,MN);
OPTS.mode=OPTS.mode*Mode_A;
Observe={};
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
for k = 1:OPTS.numsweeps
    tic;
    if strcmp(OPTS.Step_form,'Linear')
        tau=OPTS.Step;
    elseif strcmp(OPTS.Step_form,'Exponential')
        tau=OPTS.Beta_serious(k+1)-OPTS.Beta_serious(k);
    else
        'Warning: no define step method'
    end
    %%% Update the mu
    [mu,Minput]=Calculate_Hnew(A,L,LN,M,MN,OPTS,tau);
    Observe{1,k}=mu;
    clear L LN
    %%%Optimization sweep
    if OPTS.update==3
        [A,sWeight,Mode_A,error,chi_Band_max]=two_site_update(A,Minput,OPTS,tau);
    elseif OPTS.update==2
        [A,sWeight,Mode_A,chi_Band_max]=one_site_update(A,Minput,OPTS,tau);
    elseif OPTS.update==1
        [A,sWeight,Mode_A,error,chi_Band_max,test_error]=CBE_update(A,Minput,OPTS,tau);
    else
        'Warning: no update method'
    end
    clear Minput
    OPTS.mode=OPTS.mode*Mode_A;
    %%% Update Left-boundary tensor of N
    LN = {};
    LN{1} = reshape(1,[1,1,1]);%left MPO boundary
    if strcmp(OPTS.Dev,'CPU')
        for p = 1:Nsites
            LN{p+1} = ncon({LN{p},MN{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
        end
    else
        for p = 1:Nsites
            LN{p+1} = gather(ncon({gpuArray(LN{p}),gpuArray(MN{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
                {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
        end
    end
    N=LN{Nsites+1}(:);
    %%% Newton iteration to modify the particle number
    iter_step=0;
    while abs(N-OPTS.filling*Nsites)>OPTS.deltan
        [A,sWeight,LN,Mode_A,N]=Newton_iter(A,LN,MN,OPTS);
        OPTS.mode=OPTS.mode*Mode_A;
        iter_step=iter_step+1;
        if iter_step>OPTS.maxTEBD
            'Warnning: Cannot convergent the particle number'
            fprintf('Sweep: %2d of %3d, Nerror: %4.4d, N: %4.4f\n',k,OPTS.numsweeps, ...
                abs(N-OPTS.filling*Nsites),N);
            break
        end
    end
    %%% Update Left-boundary tensor of H
    L = {};
    L{1} = reshape(1,[1,1,1]);%left MPO boundary
    if strcmp(OPTS.Dev,'CPU')
        for p = 1:Nsites
            L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
        end
    else
        for p = 1:Nsites
            L{p+1} = gather(ncon({gpuArray(L{p}),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
                {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
        end
    end
    %%%end-up and Observe
    OPTS.beta=OPTS.beta+tau;
    Ob_E=L{Nsites+1}(:);
    Ob_N = TDVPRho_OneSiteObservation(A,sWeight,OPTS.Oper{2});
    Observe{2,k}=OPTS.beta;
    Observe{3,k}=Ob_E;
    Observe{4,k}=Ob_N;
    if strcmp(OPTS.Obser,'On') && mod(k,OPTS.Obser_step)==0
        Observe{5,k} = gpu_TDVPRho_TwoSiteObservation(A,sWeight,OPTS.Oper{1});
        Observe{6,k} = gpu_TDVPRho_TwoSiteObservation(A,sWeight,OPTS.Oper{2});
        Observe{7,k} = gpu_TDVPRho_exciton_count(A,sWeight,OPTS.Oper{2},Structure);
        Observe{8,k} = gpu_TDVPRho_Biexciton_count(A,sWeight,OPTS.Oper{2},Structure);
        Observe{9,k} = gpu_TDVPRho_TwoBiexciton_Observation(A,sWeight,OPTS.Oper{1},Structure);
    end
    time_run=str2double(num2str(toc))/60;
    if OPTS.update==3
        fprintf('Sweep:%2d of%3d,CutEr:%3.2d,E:%4.4d,N:%4.4f,Band:%3d,Step:%2d,Nerror:%4.4d,T:%3.2f min\n',k,OPTS.numsweeps, ...
            max(error),Ob_E,sum(Ob_N),max(chi_Band_max),iter_step,abs(N-OPTS.filling*Nsites),time_run);
    elseif OPTS.update==2
        fprintf('Sweep:%2d of%3d,NoCut,E:%4.4d,N:%4.4f,Band:%3d,Step:%2d,Nerror:%4.4d,T:%3.2f min\n',k,OPTS.numsweeps, ...
            Ob_E,sum(Ob_N),max(chi_Band_max),iter_step,abs(N-OPTS.filling*Nsites),time_run);
    elseif OPTS.update==1
        fprintf('Sweep:%2d of%3d,CutEr:%3.2d,ExEr:%3.2d,E:%4.4d,N:%4.4f,Band:%3d,Step:%2d,Nerror: %4.4d,T:%3.2f min\n',k,OPTS.numsweeps, ...
            max(error),max(test_error),Ob_E,sum(Ob_N),max(chi_Band_max),iter_step,abs(N-OPTS.filling*Nsites),time_run);
    end
    if max(chi_Band_max)>1000
       OPTS.update=2;
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [A,L,LN,Mode_A]=warm_up(A,M,MN)
%%%%% left-to-right 'warmup', put MPS in right orthogonal form
L = {};LN = {};
L{1} = reshape(1,[1,1,1]);%left MPO boundary
LN{1} = reshape(1,[1,1,1]);%left MPO boundary
Nsites = length(A);
Mode_A=1;
for p = 1:Nsites - 1
    chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
    [qtemp,rtemp] = qr(reshape(A{p},[chil*chid1*chid2,chir]),0);
    A{p} = reshape(qtemp,[chil,chid1,chid2,chir]);
    Mode_A=Mode_A*norm(rtemp(:));
    A{p+1} = ncon({rtemp,A{p+1}},{[-1,1],[1,-2,-3,-4]})/norm(rtemp(:));
    L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
    LN{p+1} = ncon({LN{p},MN{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
end
chil = size(A{Nsites},1); chir = size(A{Nsites},4); chid1 = size(A{Nsites},2); chid2 = size(A{Nsites},3);
[qtemp,stemp] = qr(reshape(A{Nsites},[chil*chid1*chid2,chir]),0);
Mode_A=Mode_A*sqrt(trace(stemp*stemp'));% orthogonal constant
sWeight = stemp./sqrt(trace(stemp*stemp'));
A{Nsites} = reshape(qtemp*sWeight,[chil,chid1,chid2,chir]);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [mu,Minput]=Calculate_Hnew(A,L,LN,M,MN,OPTS,tau)
Nsites = length(A);
RN = reshape(1,[1,1,1]); %right MPO boundary
R = reshape(1,[1,1,1]); %right MPO boundary
NPN=0;NPH=0;
if strcmp(OPTS.Dev,'CPU')
    %get the mu
    for p = Nsites:-1:2
        chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
        rho=reshape(A{p},[chil*chir*chid1*chid2,1]);
        rho_rn = doApply_onesite(rho,LN{p},MN{p},RN);
        rho_rn = doApply_onesite(rho_rn,LN{p},MN{p},RN);
        rho_rh = doApply_onesite(rho,L{p},M{p},R);
        rho_rh = doApply_onesite(rho_rh,LN{p},MN{p},RN);

        [utemp,stemp,vtemp] = svd(reshape(rho,[chil,chid1*chid2*chir]),'econ');
        Mode_cv=sqrt(sum(diag(stemp).^2));stemp=stemp/Mode_cv;rhob=utemp*stemp;
        A{p} = reshape(vtemp',[chil,chid1,chid2,chir]);
        RN = ncon({MN{p},RN,A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
        R = ncon({M{p},R,A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});

        A{p-1} = ncon({A{p-1},rhob},{[-1,-2,-3,1],[1,-4]});
        rhob=reshape(rhob,[chil*chil,1]);
        rhob_rn = doApply_connect(rhob,LN{p},RN);
        rhob_rn = doApply_connect(rhob_rn,LN{p},RN);
        rhob_rh = doApply_connect(rhob,L{p},R);
        rhob_rh = doApply_connect(rhob_rh,LN{p},RN);

        norm_rho=rho'*rho;norm_rhob=rhob'*rhob;
        NPN=NPN+rho'*rho_rn/norm_rho-rhob'*rhob_rn/norm_rhob;
        NPH=NPH+rho'*rho_rh/norm_rho-rhob'*rhob_rh/norm_rhob;
        LN{p} = [];L{p} = [];
    end
    chil = size(A{1},1); chir = size(A{1},4);chid1 = size(A{1},2);chid2 = size(A{1},3);
    rho=reshape(A{1},[chil*chir*chid1*chid2,1]);
    rho_rn = doApply_onesite(rho,LN{1},MN{1},RN);
    rho_rn = doApply_onesite(rho_rn,LN{1},MN{1},RN);
    rho_rh = doApply_onesite(rho,L{1},M{1},R);
    rho_rh = doApply_onesite(rho_rh,LN{1},MN{1},RN);
    norm_rho=rho'*rho;
    NPN=NPN+rho'*rho_rn/norm_rho;
    NPH=NPH+rho'*rho_rh/norm_rho;
    N=ncon({MN{1},RN,A{1},conj(A{1})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
    H=ncon({M{1},R,A{1},conj(A{1})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
else
    %get the mu
    for p = Nsites:-1:2
        chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
        rho=gpuArray(reshape(A{p},[chil*chir*chid1*chid2,1]));
        rho_rn = doApply_onesite(rho,gpuArray(LN{p}),gpuArray(MN{p}),RN);
        rho_rn = doApply_onesite(rho_rn,gpuArray(LN{p}),gpuArray(MN{p}),RN);
        rho_rh = doApply_onesite(rho,gpuArray(L{p}),gpuArray(M{p}),R);
        rho_rh = doApply_onesite(rho_rh,gpuArray(LN{p}),gpuArray(MN{p}),RN);

        [utemp,stemp,vtemp] = svd(reshape(rho,[chil,chid1*chid2*chir]),'econ');
        Mode_cv=sqrt(sum(diag(stemp).^2));stemp=stemp/Mode_cv;rhob=utemp*stemp;
        A{p} = reshape(vtemp',[chil,chid1,chid2,chir]);
        clear utemp stemp vtemp
        RN = ncon({gpuArray(MN{p}),RN,A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
        R = ncon({gpuArray(M{p}),R,A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});

        A{p-1} = gather(ncon({gpuArray(A{p-1}),rhob},{[-1,-2,-3,1],[1,-4]}));
        rhob=reshape(rhob,[chil*chil,1]);
        rhob_rn = doApply_connect(rhob,gpuArray(LN{p}),RN);
        rhob_rn = doApply_connect(rhob_rn,gpuArray(LN{p}),RN);
        rhob_rh = doApply_connect(rhob,gpuArray(L{p}),R);
        rhob_rh = doApply_connect(rhob_rh,gpuArray(LN{p}),RN);

        norm_rho=rho'*rho;norm_rhob=rhob'*rhob;
        NPN=NPN+rho'*rho_rn/norm_rho-rhob'*rhob_rn/norm_rhob;
        NPH=NPH+rho'*rho_rh/norm_rho-rhob'*rhob_rh/norm_rhob;
        LN{p} = [];L{p} = [];A{p}=gather(A{p});
    end
    chil = size(A{1},1); chir = size(A{1},4);chid1 = size(A{1},2);chid2 = size(A{1},3);
    rho=gpuArray(reshape(A{1},[chil*chir*chid1*chid2,1]));
    rho_rn = doApply_onesite(rho,gpuArray(LN{1}),gpuArray(MN{1}),RN);
    rho_rn = doApply_onesite(rho_rn,gpuArray(LN{1}),gpuArray(MN{1}),RN);
    rho_rh = doApply_onesite(rho,gpuArray(L{1}),gpuArray(M{1}),R);
    rho_rh = doApply_onesite(rho_rh,gpuArray(LN{1}),gpuArray(MN{1}),RN);
    norm_rho=rho'*rho;
    NPN=NPN+rho'*rho_rn/norm_rho;
    NPH=NPH+rho'*rho_rh/norm_rho;
    A_gpu=gpuArray(A{1});
    N=ncon({gpuArray(MN{1}),RN,A_gpu,conj(A_gpu)},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
    H=ncon({gpuArray(M{1}),R,A_gpu,conj(A_gpu)},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
    clear A_gpu rho rhob
    NPN=gather(NPN);NPH=gather(NPH);
    H=gather(H);N=gather(N);
end
slopen=4*(real(NPN)-N^2);slopeh=4*(real(NPH)-N*H);
mu=(tau*slopeh+4*(OPTS.filling*Nsites-N))/(tau*slopen);
%Get new Ham
Minput={};
for k = 1:Nsites
    chil=size(M{k},1);chir=size(M{k},2);chid=size(M{k},3);
    if k==1
        Mid_M=zeros(1,chir+2,chid,chid);
        Mid_M(1,1:chir,:,:)=M{k};
        MN{k}(1,2,:,:)=-mu*MN{k}(1,2,:,:);
        Mid_M(1,1+chir:chir+2,:,:)=MN{k};
        Minput{k}=Mid_M;
    elseif k==Nsites
        Mid_M=zeros(chil+2,1,chid,chid);
        Mid_M(1:chil,1,:,:)=M{k};
        MN{k}(1,1,:,:)=-mu*MN{k}(1,1,:,:);
        Mid_M(1+chil:chil+2,1,:,:)=MN{k};
        Minput{k}=Mid_M;
    else
        Mid_M=zeros(chil+2,chir+2,chid,chid);
        Mid_M(1:chil,1:chir,:,:)=M{k};
        MN{k}(1,2,:,:)=-mu*MN{k}(1,2,:,:);
        Mid_M(1+chil:chil+2,1+chir:chir+2,:,:)=MN{k};
        Minput{k}=Mid_M;
    end
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [A,sWeight,LN,Mode_A,N]=Newton_iter(A,LN,MN,OPTS)
Nsites = length(A);
RN = reshape(1,[1,1,1]); %right MPO boundary
NPN=0;
if strcmp(OPTS.Dev,'CPU')
    %get gradiant
    for p = Nsites:-1:2
        chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
        rho=reshape(A{p},[chil*chir*chid1*chid2,1]);
        rho_rn = doApply_onesite(rho,LN{p},MN{p},RN);
        rho_rn = doApply_onesite(rho_rn,LN{p},MN{p},RN);

        [utemp,stemp,vtemp] = svd(reshape(rho,[chil,chid1*chid2*chir]),'econ');
        Mode_cv=sqrt(sum(diag(stemp).^2));stemp=stemp/Mode_cv;rhob=utemp*stemp;
        A{p} = reshape(vtemp',[chil,chid1,chid2,chir]);
        RN = ncon({MN{p},RN,A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});

        A{p-1} = ncon({A{p-1},rhob},{[-1,-2,-3,1],[1,-4]});
        rhob=reshape(rhob,[chil*chil,1]);
        rhob_rn = doApply_connect(rhob,LN{p},RN);
        rhob_rn = doApply_connect(rhob_rn,LN{p},RN);

        norm_rho=rho'*rho;norm_rhob=rhob'*rhob;
        NPN=NPN+rho'*rho_rn/norm_rho-rhob'*rhob_rn/norm_rhob;
        LN{p} = [];
    end
    chil = size(A{1},1); chir = size(A{1},4);chid1 = size(A{1},2);chid2 = size(A{1},3);
    rho=reshape(A{1},[chil*chir*chid1*chid2,1]);
    rho_rn = doApply_onesite(rho,LN{1},MN{1},RN);
    rho_rn = doApply_onesite(rho_rn,LN{1},MN{1},RN);
    norm_rho=rho'*rho;
    NPN=NPN+rho'*rho_rn/norm_rho;
    N=ncon({MN{1},RN,A{1},conj(A{1})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
    slope=N^2-real(NPN);
    dmu=-0.5*(N-OPTS.filling*Nsites)/slope;
    %update and renormalize MPS
    gate=expm(-dmu*OPTS.Oper{2});
    for p = 1:Nsites
        A{p} = ncon({gate,A{p}},{[-2,1],[-1,1,-3,-4]});
    end
    LN = {};sWeight={};
    LN{1} = reshape(1,[1,1,1]);%left MPO boundary
    Mode_A=1;sWeight{1}=1;
    for p = 1:Nsites - 1
        chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
        [utemp,stemp,vtemp] = svd(reshape(A{p},[chil*chid1*chid2,chir]),'econ');
        A{p} = reshape(utemp,[chil,chid1,chid2,chir]);
        Mode_cv=sqrt(sum(diag(stemp).^2));sWeight{p+1}=stemp/Mode_cv;
        Mode_A=Mode_A*Mode_cv;
        A{p+1} = ncon({sWeight{p+1}*vtemp',A{p+1}},{[-1,1],[1,-2,-3,-4]});
        LN{p+1} = ncon({LN{p},MN{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
    end
else
    %get gradiant
    for p = Nsites:-1:2
        chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
        rho=gpuArray(reshape(A{p},[chil*chir*chid1*chid2,1]));
        rho_rn = doApply_onesite(rho,gpuArray(LN{p}),gpuArray(MN{p}),RN);
        rho_rn = doApply_onesite(rho_rn,gpuArray(LN{p}),gpuArray(MN{p}),RN);

        [utemp,stemp,vtemp] = svd(reshape(rho,[chil,chid1*chid2*chir]),'econ');
        Mode_cv=sqrt(sum(diag(stemp).^2));stemp=stemp/Mode_cv;rhob=utemp*stemp;
        A{p} = reshape(vtemp',[chil,chid1,chid2,chir]);
        clear utemp stemp vtemp
        RN = ncon({gpuArray(MN{p}),RN,A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});

        A{p-1} = gather(ncon({gpuArray(A{p-1}),rhob},{[-1,-2,-3,1],[1,-4]}));
        rhob=reshape(rhob,[chil*chil,1]);
        rhob_rn = doApply_connect(rhob,gpuArray(LN{p}),RN);
        rhob_rn = doApply_connect(rhob_rn,gpuArray(LN{p}),RN);

        norm_rho=rho'*rho;norm_rhob=rhob'*rhob;
        NPN=NPN+rho'*rho_rn/norm_rho-rhob'*rhob_rn/norm_rhob;
        LN{p} = [];A{p}=gather(A{p});
    end
    chil = size(A{1},1); chir = size(A{1},4);chid1 = size(A{1},2);chid2 = size(A{1},3);
    rho=gpuArray(reshape(A{1},[chil*chir*chid1*chid2,1]));
    rho_rn = doApply_onesite(rho,gpuArray(LN{1}),gpuArray(MN{1}),RN);
    rho_rn = doApply_onesite(rho_rn,gpuArray(LN{1}),gpuArray(MN{1}),RN);
    norm_rho=rho'*rho;
    NPN=NPN+rho'*rho_rn/norm_rho;
    A_gpu=gpuArray(A{1});
    N=ncon({gpuArray(MN{1}),RN,A_gpu,conj(A_gpu)},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
    clear rho rhob A_gpu RN
    NPN=gather(NPN);N=gather(N);
    slope=N^2-real(NPN);
    dmu=-0.5*(N-OPTS.filling*Nsites)/slope;
    %update and renormalize MPS
    gate=expm(-dmu*OPTS.Oper{2});
    for p = 1:Nsites
        A{p} = ncon({gate,A{p}},{[-2,1],[-1,1,-3,-4]});
    end
    LN = {};sWeight={};
    LN{1} = reshape(1,[1,1,1]);%left MPO boundary
    Mode_A=1;sWeight{1}=1;
    for p = 1:Nsites - 1
        chil = size(A{p},1); chir = size(A{p},4);chid1 = size(A{p},2);chid2 = size(A{p},3);
        [utemp,stemp,vtemp] = svd(reshape(gpuArray(A{p}),[chil*chid1*chid2,chir]),'econ');
        A{p} = reshape(utemp,[chil,chid1,chid2,chir]);
        Mode_cv=sqrt(sum(diag(stemp).^2));sWeight{p+1}=stemp/Mode_cv;
        Mode_A=Mode_A*gather(Mode_cv);
        A{p+1} = gather(ncon({sWeight{p+1}*vtemp',gpuArray(A{p+1})},{[-1,1],[1,-2,-3,-4]}));
        LN{p+1} = gather(ncon({gpuArray(LN{p}),gpuArray(MN{p}),A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
        A{p}=gather(A{p});sWeight{p+1}=gather(sWeight{p+1});
    end
end
chil = size(A{Nsites},1); chir = size(A{Nsites},4); chid1 = size(A{Nsites},2); chid2 = size(A{Nsites},3);
[qtemp,stemp] = qr(reshape(A{Nsites},[chil*chid1*chid2,chir]),0);
Mode_A=Mode_A*sqrt(trace(stemp*stemp'));% orthogonal constant
sWeight{Nsites+1} = stemp./sqrt(trace(stemp*stemp'));
A{Nsites} = reshape(qtemp*sWeight{Nsites+1},[chil,chid1,chid2,chir]);
sWeight{Nsites+1}=1;
N=ncon({LN{Nsites},MN{Nsites},A{Nsites},conj(A{Nsites})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%
%Two sites update
%%%
function [A,sWeight,Mode_New,error,chi_Band_max]=two_site_update(A,M,OPTS,tau)
Nsites=length(A);
L = {};
L{1} = reshape(1,[1,1,1]);%left MPO boundary
if strcmp(OPTS.Dev,'CPU')
    for p = 1:Nsites-1
        L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
    end
else
    for p = 1:Nsites-1
        L{p+1} = gather(ncon({gpuArray(L{p}),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
            {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
    end
end
error=zeros(Nsites,1);Mode_New=1;
chi_Band_max=[];
%%%%%% time_update
%%%%%% Optimization sweep: right-to-left
gpuDevice(1);
R={};
R{Nsites} = reshape(1,[1,1,1]); %right MPO boundary
for p = Nsites-1:-1:1
    %%%%% two-site update
    if p==Nsites-1
        W=A{Nsites};
    end
    chil = size(A{p},1);chidl1=size(A{p},2);chidl2=size(A{p},3);
    chidr1=size(W,2);chidr2=size(W,3);chir = size(W,4);
    Length=chil*chidr1*chidr2*chidl1*chidl2*chir;
    psi_t = reshape(ncon({A{p},W},{[-1,-2,-3,1],[1,-4,-5,-6]}),[Length,1]);
    %%%%% Use Krylov method to update
    if strcmp(OPTS.Dev,'CPU')
        [psi_t] = Evol_kry(psi_t,OPTS,-0.5*tau,@doApply_twosite,{L{p},M{p},M{p+1},R{p+1}});
        [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chidl1*chidl2,chidr1*chidr2*chir]),'econ');
    else
        psi_t_gpu=gpuArray(psi_t);
        [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,-0.5*tau,@doApply_twosite, ...
            {gpuArray(L{p}),gpuArray(M{p}),gpuArray(M{p+1}),gpuArray(R{p+1})});
%         psi_t_gpu=double(psi_t_gpu);
        [utemp,stemp,vtemp] = svd(reshape(psi_t_gpu,[chil*chidl1*chidl2,chidr1*chidr2*chir]),'econ');
        utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);
    end
    Mode_all=sqrt(sum(diag(stemp).^2));
    chitemp = min(sum(diag(stemp)/Mode_all>OPTS.cutoff),OPTS.chi);
    chi_Band_max(p)=chitemp;
    Mode_cv=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));
    error(p)=error(p)+(Mode_all-Mode_cv)/Mode_all;
    Mode_New=Mode_New*Mode_cv; 

    sWeight = stemp(1:chitemp,1:chitemp)./Mode_cv;
    W= ncon({reshape(utemp(:,1:chitemp),[chil,chidl1,chidl2,chitemp]),sWeight},{[-1,-2,-3,1],[1,-4]});
    A{p+1} = reshape(vtemp(:,1:chitemp)',[chitemp,chidr1,chidr2,chir]);
        
    %%%%% new block Hamiltonian MPO
    if strcmp(OPTS.Dev,'CPU')
        R{p} = ncon({M{p+1},R{p+1},A{p+1},conj(A{p+1})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
    else
        R{p} = gather(ncon({gpuArray(M{p+1}),gpuArray(R{p+1}),gpuArray(A{p+1}),conj(gpuArray(A{p+1}))}, ...
            {[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]}));
    end
    if p~=1 %%%%time back update
        chil = size(W,1); chir = size(W,4); chid1 = size(W,2); chid2 = size(W,3);
        Length=chil*chid1*chid2*chir;
        W = reshape(W,[Length,1]);
        %%%%% Use Krylov method to update
        if strcmp(OPTS.Dev,'CPU')
            [W] = Evol_kry(W,OPTS,0.5*tau,@doApply_onesite,{L{p},M{p},R{p}});
            W = reshape(W,[chil,chid1,chid2,chir]);
        else
            psi_t_gpu=gpuArray(W);
            [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,0.5*tau,@doApply_onesite,...
                {gpuArray(L{p}),gpuArray(M{p}),gpuArray(R{p})});
            W = gather(reshape(psi_t_gpu,[chil,chid1,chid2,chir]));
        end
    end
    L{p+1}=[];L{p}=[];
end
%%%%%% left boundary tensor
chil = size(W,1);chid1 = size(W,2);chid2 = size(W,3); chir = size(W,4);
[utemp,stemp,vtemp] = svd(reshape(W,[chil,chid1*chid2*chir]),'econ');
Mode_cv=sqrt(trace(stemp.^2));
Mode_New=Mode_New*Mode_cv;
sWeight = utemp*stemp./Mode_cv;
A{1} = reshape(sWeight*vtemp',[chil,chid1,chid2,chir]);
%%%%%% end one update
gpuDevice(2);
sWeight={};
L = reshape(1,[1,1,1]);%left MPO boundary
sWeight{1}=1;
%%%%%% Optimization sweep: left-to-right
for p = 1:Nsites-1
    if p==1
        W=A{1};
    end
    %%%%% two-site update
    chil = size(W,1); chidl1=size(W,2);chidl2=size(W,3);
    chidr1=size(A{p+1},2);chidr2=size(A{p+1},3);chir = size(A{p+1},4);
    Length=chil*chidl1*chidl2*chidr1*chidr2*chir;
    psi_t = reshape(ncon({W,A{p+1}},{[-1,-2,-3,1],[1,-4,-5,-6]}),[Length,1]);
    %%%%% Use Krylov method to update
    if strcmp(OPTS.Dev,'CPU')
        [psi_t] = Evol_kry(psi_t,OPTS,-0.5*tau,@doApply_twosite,{L,M{p},M{p+1},R{p+1}});
        [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chidl1*chidl2,chidr1*chidr2*chir]),'econ');
    else
        psi_t_gpu=gpuArray(psi_t);
        [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,-0.5*tau,@doApply_twosite, ...
            {gpuArray(L),gpuArray(M{p}),gpuArray(M{p+1}),gpuArray(R{p+1})});
%         psi_t_gpu=double(psi_t_gpu);
        [utemp,stemp,vtemp] = svd(reshape(psi_t_gpu,[chil*chidl1*chidl2,chidr1*chidr2*chir]),'econ');
        utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);
    end
    Mode_all=sqrt(sum(diag(stemp).^2));
    chitemp = min(sum(diag(stemp)/Mode_all>OPTS.cutoff),OPTS.chi);
    chi_Band_max(p)=chitemp;
    A{p} = reshape(utemp(:,1:chitemp),[chil,chidl1,chidl2,chitemp]);
    Mode_cv=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));
    error(p)=error(p)+abs(Mode_all-Mode_cv)/Mode_all;
    Mode_New=Mode_New*Mode_cv;

    sWeight{p+1} = stemp(1:chitemp,1:chitemp)./Mode_cv;
    W= ncon({sWeight{p+1},reshape(vtemp(:,1:chitemp)',[chitemp,chidr1,chidr2,chir])},{[-1,1],[1,-2,-3,-4]});

    %%%%% new block Hamiltonian
    if strcmp(OPTS.Dev,'CPU')
        L = ncon({L,M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
    else
        L = gather(ncon({gpuArray(L),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
            {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
    end

    if p~=Nsites-1
        chil = size(W,1); chir = size(W,4); chid1 = size(W,2); chid2 = size(W,3);
        Length=chil*chid1*chid2*chir;
        W = reshape(W,[Length,1]);
        %%%%% Use Krylov method to update
        if strcmp(OPTS.Dev,'CPU')
            [W] = Evol_kry(W,OPTS,0.5*tau,@doApply_onesite,{L,M{p+1},R{p+1}});
            W = reshape(W,[chil,chid1,chid2,chir]);
        else
            psi_t_gpu=gpuArray(W);
            [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,0.5*tau,@doApply_onesite,...
                {gpuArray(L),gpuArray(M{p+1}),gpuArray(R{p+1})});
            W = gather(reshape(psi_t_gpu,[chil,chid1,chid2,chir]));
        end
    end
    R{p}=[];R{p+1}=[];
end
%%%%%% right boundary tensor
chil = size(W,1); chid1 = size(W,2);chid2 = size(W,3); chir = size(W,4);
[utemp,stemp,vtemp] = svd(reshape(W,[chil*chid1*chid2,chir,1]),'econ');    
Mode_cv=sqrt(trace(stemp.^2));
Mode_New=Mode_New*Mode_cv;
sWeight{Nsites+1} = (stemp./Mode_cv)*vtemp';
A{Nsites} = reshape(utemp*sWeight{Nsites+1},[chil,chid1,chid2,chir]);
sWeight{Nsites+1}=1;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%
%One site update
%%%
function [A,sWeight,Mode_New,chi_Band_max]=one_site_update(A,M,OPTS,tau)
Nsites=length(A);
L = {};
L{1} = reshape(1,[1,1,1]);%left MPO boundary
if strcmp(OPTS.Dev,'CPU')
    for p = 1:Nsites-1
        L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
    end
else
    for p = 1:Nsites-1
        L{p+1} = gather(ncon({gpuArray(L{p}),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
            {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
    end
end
Mode_New=1;
chi_Band_max=[];
%%%%%% time_update
%%%%%% Optimization sweep: right-to-left
R={};
R{Nsites} = reshape(1,[1,1,1]); %right MPO boundary
for p = Nsites:-1:1
    %%%%% two-site update
    if p==Nsites
        W=A{Nsites};
    end
    chil = size(W,1);chid1=size(W,2);chid2=size(W,3);chir = size(W,4);
    Length=chil*chid1*chid2*chir;
    W = reshape(W,[Length,1]);
    %%%%% Use Krylov method to update
    if strcmp(OPTS.Dev,'CPU')
        [W] = Evol_kry(W,OPTS,-0.5*tau,@doApply_onesite,{L{p},M{p},R{p}});
        [utemp,stemp,vtemp] = svd(reshape(W,[chil,chid1*chid2*chir]),'econ');
    else
        psi_t_gpu=gpuArray(W);
        [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,-0.5*tau,@doApply_onesite,...
            {gpuArray(L{p}),gpuArray(M{p}),gpuArray(R{p})});
        [utemp,stemp,vtemp] = svd(reshape(psi_t_gpu,[chil,chid1*chid2*chir]),'econ');
        utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);
    end
    chi_Band_max(p)=size(stemp,1);
    Mode_cv=sqrt(sum(diag(stemp).^2));
    Mode_New=Mode_New*Mode_cv;
    sWeight=stemp/Mode_cv;
    C=utemp*sWeight;
    A{p} = reshape(vtemp',[chil,chid1,chid2,chir]);
    if p~=1 %%%%time back update
        chil = size(C,1); chir = size(C,2);
        Length=chil*chir;
        C = reshape(C,[Length,1]);
        %%%%% update R tensor and back time update
        if strcmp(OPTS.Dev,'CPU')
            R{p-1} = ncon({M{p},R{p},A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
            [C] = Evol_kry(C,OPTS,0.5*tau,@doApply_connect,{L{p},R{p-1}});
            W= ncon({A{p-1},reshape(C,[chil,chir])},{[-1,-2,-3,1],[1,-4]});
        else
            R{p-1} = gather(ncon({gpuArray(M{p}),gpuArray(R{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
                {[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]}));
            psi_t_gpu=gpuArray(C);
            [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,0.5*tau,@doApply_connect,{gpuArray(L{p}),gpuArray(R{p-1})});
            W= ncon({A{p-1},gather(reshape(psi_t_gpu,[chil,chir]))},{[-1,-2,-3,1],[1,-4]});
        end
    else
        %%%%%% left boundary tensor
        A{1} = reshape(ncon({C,A{p}},{[-1,1],[1,-2,-3,-4]}),[chil,chid1,chid2,chir]);
    end
    L{p}=[];
end
%%%%%% end one update
sWeight={};
L = reshape(1,[1,1,1]);%left MPO boundary
sWeight{1}=1;
%%%%%% Optimization sweep: left-to-right
for p = 1:Nsites
    if p==1
        W=A{1};
    end
    %%%%% one-site update
    chil = size(W,1); chid1=size(W,2);chid2=size(W,3);chir = size(W,4);
    Length=chil*chid1*chid2*chir;
    W = reshape(W,[Length,1]);
    %%%%% Use Krylov method to update
    if strcmp(OPTS.Dev,'CPU')
        [W] = Evol_kry(W,OPTS,-0.5*tau,@doApply_onesite,{L,M{p},R{p}});
        [utemp,stemp,vtemp] = svd(reshape(W,[chil*chid1*chid2,chir]),'econ');
    else
        psi_t_gpu=gpuArray(W);
        [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,-0.5*tau,@doApply_onesite,...
            {gpuArray(L),gpuArray(M{p}),gpuArray(R{p})});
        [utemp,stemp,vtemp] = svd(reshape(psi_t_gpu,[chil*chid1*chid2,chir]),'econ');
        utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);
    end
    chi_Band_max(p)=size(stemp,1);
    Mode_cv=sqrt(sum(diag(stemp).^2));
    Mode_New=Mode_New*Mode_cv;
    sWeight{p+1}=stemp/Mode_cv;
    C=sWeight{p+1}*vtemp';
    A{p} = reshape(utemp,[chil,chid1,chid2,chir]);
    if p~=Nsites
        chil = size(C,1); chir = size(C,2);
        Length=chil*chir;
        C = reshape(C,[Length,1]);
        %%%%% update L tensor and back update
        if strcmp(OPTS.Dev,'CPU')
            L = ncon({L,M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
            [C] = Evol_kry(C,OPTS,0.5*tau,@doApply_connect,{L,R{p}});
            W= ncon({reshape(C,[chil,chir]),A{p+1}},{[-1,1],[1,-2,-3,-4]});
        else
            L = gather(ncon({gpuArray(L),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
                {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
            psi_t_gpu=gpuArray(C);
            [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,0.5*tau,@doApply_connect,...
                {gpuArray(L),gpuArray(R{p})});
            W= ncon({gather(reshape(psi_t_gpu,[chil,chir])),A{p+1}},{[-1,1],[1,-2,-3,-4]});
        end
    else
        %%%%%% right boundary tensor
        A{Nsites} = reshape(ncon({A{p},C},{[-1,-2,-3,1],[1,-4]}),[chil,chid1,chid2,chir]);
        sWeight{Nsites+1}=1;
    end
    R{p}=[];
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%
%One site CBE_update PHYSICAL REVIEW LETTERS 130, 246402 (2023) and PHYSICAL REVIEW LETTERS 133, 026401 (2024)
%%%
function [A,sWeight,Mode_New,error,chi_Band_max,test_error]=CBE_update(A,M,OPTS,tau)
Nsites=length(A);
L = {};
L{1} = reshape(1,[1,1,1]);%left MPO boundary
if strcmp(OPTS.Dev,'CPU')
    for p = 1:Nsites-1
        L{p+1} = ncon({L{p},M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
    end
else
    for p = 1:Nsites-1
        L{p+1} = gather(ncon({gpuArray(L{p}),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
            {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
    end
end
error=zeros(Nsites,1);Mode_New=1;
chi_Band_max=[];
test_error=zeros(Nsites,1);
%%%%%% time_update
%%%%%% Optimization sweep: right-to-left
R={};
R{Nsites} = reshape(1,[1,1,1]); %right MPO boundary
for p = Nsites:-1:2
    if p==Nsites
        W=A{Nsites};
    end
    %%%%% Use Krylov method to update
    if strcmp(OPTS.Dev,'CPU')
        [L_here,A_ex,psi_t,test]=shrewd_selection_RL(A{p-1},W,L{p-1},M{p-1},M{p},R{p},OPTS);
        chil=size(psi_t,1);chid1=size(psi_t,2);chid2=size(psi_t,3);chir=size(psi_t,4);

        [psi_t] = Evol_kry(reshape(psi_t,[chil*chid1*chid2*chir,1]),OPTS,-0.5*tau,@doApply_onesite,{L_here,M{p},R{p}});
        [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil,chid1*chid2*chir]),'econ');
    else
        [L_here,A_ex,psi_t,test]=shrewd_selection_RL(gpuArray(A{p-1}),gpuArray(W),gpuArray(L{p-1}),...
            gpuArray(M{p-1}),gpuArray(M{p}),gpuArray(R{p}),OPTS);
        chil=size(psi_t,1);chid1=size(psi_t,2);chid2=size(psi_t,3);chir=size(psi_t,4);
        A_ex=gather(A_ex);
        [psi_t] = Evol_kry(reshape(psi_t,[chil*chid1*chid2*chir,1]),OPTS,-0.5*tau,@doApply_onesite,...
            {L_here,gpuArray(M{p}),gpuArray(R{p})});
        [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil,chid1*chid2*chir]),'econ');
        utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);L_here=gather(L_here);
    end
    test_error(p)=test_error(p)+gather(test);
    Mode_all=sqrt(sum(diag(stemp).^2));
    chitemp = min(sum(diag(stemp)/Mode_all>OPTS.cutoff),OPTS.chi);
    chi_Band_max(p)=chitemp;
    A{p} = reshape(vtemp(:,1:chitemp)',[chitemp,chid1,chid2,chir]);
    Mode_cv=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));
    error(p)=error(p)+(Mode_all-Mode_cv)/Mode_all;
    Mode_New=Mode_New*Mode_cv; 
    %%%%%% back time update
    sWeight{p} = stemp(1:chitemp,1:chitemp)./Mode_cv;
    C = utemp(:,1:chitemp)*sWeight{p};
    chil = size(C,1); chir = size(C,2);
    Length=chil*chir;
    psi_t = reshape(C,[Length,1]);
    if strcmp(OPTS.Dev,'CPU')
        %%%%% update R tensor
        R{p-1} = ncon({M{p},R{p},A{p},conj(A{p})},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});
        %%%%% Use Krylov method to back update
        [psi_t] = Evol_kry(psi_t,OPTS,0.5*tau,@doApply_connect,{L_here,R{p-1}});
        W= ncon({A_ex,reshape(psi_t,[chil,chir])},{[-1,-2,-3,1],[1,-4]});
    else
        %%%%% update R tensor
        R{p-1} = gather(ncon({gpuArray(M{p}),gpuArray(R{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
            {[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]}));
        %%%%% Use Krylov method to back update
        psi_t_gpu = gpuArray(psi_t);
        [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,0.5*tau,@doApply_connect,{gpuArray(L_here),gpuArray(R{p-1})});
        W= gather(ncon({gpuArray(A_ex),reshape(psi_t_gpu,[chil,chir])},{[-1,-2,-3,1],[1,-4]}));
        clear psi_t_gpu A_ex L_here
    end
    L{p}=[];
end
chil=size(W,1);chid1=size(W,2);chid2=size(W,3);chir=size(W,4);
Length=chil*chid1*chid2*chir;
psi_t = reshape(W,[Length,1]);
if strcmp(OPTS.Dev,'CPU')
    [psi_t] = Evol_kry(psi_t,OPTS,-0.5*tau,@doApply_onesite,{L{1},M{1},R{1}});
    [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil,chid1*chid2*chir]),'econ');
else
    psi_t_gpu=gpuArray(psi_t);
    [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,-0.5*tau,@doApply_onesite,...
        {gpuArray(L{1}),gpuArray(M{1}),gpuArray(R{1})});
    [utemp,stemp,vtemp] = svd(reshape(psi_t_gpu,[chil,chid1*chid2*chir]),'econ');
    utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);
    clear psi_t_gpu
end
Mode_cv=sqrt(trace(stemp.^2));
Mode_New=Mode_New*Mode_cv;
sWeight{1} = utemp*stemp./Mode_cv;
A{1} = reshape(sWeight{1}*vtemp',[chil,chid1,chid2,chir]);
sWeight{1}=1;
%%%%%%%%%%%%% end one update
L = reshape(1,[1,1,1]);%left MPO boundary
%%%%%% Optimization sweep: left-to-right
for p = 1:Nsites-1
    if p==1
        W=A{1};
    end
    %%%%% Use Krylov method to update
    if strcmp(OPTS.Dev,'CPU')
        [R_here,psi_t,B_ex,test]=shrewd_selection_LR(W,A{p+1},L,M{p},M{p+1},R{p+1},OPTS);
        chil=size(psi_t,1);chid1=size(psi_t,2);chid2=size(psi_t,3);chir=size(psi_t,4);
        psi_t=reshape(psi_t,[chil*chid1*chid2*chir,1]);

        [psi_t] = Evol_kry(reshape(psi_t,[chil*chid1*chid2*chir,1]),OPTS,-0.5*tau,@doApply_onesite,{L,M{p},R_here});
        [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chid1*chid2,chir]),'econ');
    else
        [R_here,psi_t,B_ex,test]=shrewd_selection_LR(gpuArray(W),gpuArray(A{p+1}),gpuArray(L),...
            gpuArray(M{p}),gpuArray(M{p+1}),gpuArray(R{p+1}),OPTS);
        chil=size(psi_t,1);chid1=size(psi_t,2);chid2=size(psi_t,3);chir=size(psi_t,4);
        psi_t=reshape(psi_t,[chil*chid1*chid2*chir,1]);
        B_ex=gather(B_ex);
        [psi_t] = Evol_kry(reshape(psi_t,[chil*chid1*chid2*chir,1]),OPTS,-0.5*tau,@doApply_onesite,...
            {gpuArray(L),gpuArray(M{p}),R_here});
        [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chid1*chid2,chir]),'econ');
        utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);R_here=gather(R_here);
    end
    test_error(p)=test_error(p)+gather(test);
    Mode_all=sqrt(sum(diag(stemp).^2));
    chitemp = min(sum(diag(stemp)/Mode_all>OPTS.cutoff),OPTS.chi);
    chi_Band_max(p)=chitemp;
    A{p} = reshape(utemp(:,1:chitemp),[chil,chid1,chid2,chitemp]);
    Mode_cv=sqrt(sum(diag(stemp(1:chitemp,1:chitemp)).^2));
    error(p)=error(p)+abs(Mode_all-Mode_cv)/Mode_all;
    Mode_New=Mode_New*Mode_cv;
    %%%%%% back time update
    sWeight{p+1} = stemp(1:chitemp,1:chitemp)./Mode_cv;
    C=sWeight{p+1}*vtemp(:,1:chitemp)';
    chil = size(C,1); chir = size(C,2);
    Length=chil*chir;
    psi_t = reshape(C,[Length,1]);
    if strcmp(OPTS.Dev,'CPU')
        %%%%% update L tensor
        L = ncon({L,M{p},A{p},conj(A{p})},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
        %%%%% Use Krylov method to back update
        [psi_t] = Evol_kry(psi_t,OPTS,0.5*tau,@doApply_connect,{L,R_here});
        W= ncon({reshape(psi_t,[chil,chir]),B_ex},{[-1,1],[1,-2,-3,-4]});
    else
        %%%%% update L tensor
        L = gather(ncon({gpuArray(L),gpuArray(M{p}),gpuArray(A{p}),conj(gpuArray(A{p}))}, ...
            {[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]}));
        %%%%% Use Krylov method to back update
        psi_t_gpu=gpuArray(psi_t);
        [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,0.5*tau,@doApply_connect,...
            {gpuArray(L),gpuArray(R_here)});
        W= gather(ncon({reshape(psi_t_gpu,[chil,chir]),gpuArray(B_ex)},{[-1,1],[1,-2,-3,-4]}));
        clear R_here B_ex psi_t_gpu
    end
    R{p}=[];
end
chil = size(W,1); chid1=size(W,2);chid2=size(W,3);chir = size(W,4);
Length=chil*chid1*chid2*chir;
psi_t = reshape(W,[Length,1]);
%%%%% Use Krylov method to update
if strcmp(OPTS.Dev,'CPU')
    [psi_t] = Evol_kry(psi_t,OPTS,-0.5*tau,@doApply_onesite,{L,M{Nsites},R{Nsites}});
    [utemp,stemp,vtemp] = svd(reshape(psi_t,[chil*chid1*chid2,chir]),'econ');
else
    psi_t_gpu=gpuArray(psi_t);
    [psi_t_gpu] = Evol_kry(psi_t_gpu,OPTS,-0.5*tau,@doApply_onesite,...
        {gpuArray(L),gpuArray(M{Nsites}),gpuArray(R{Nsites})});
    [utemp,stemp,vtemp] = svd(reshape(psi_t_gpu,[chil*chid1*chid2,chir]),'econ');
    utemp=gather(utemp);stemp=gather(stemp);vtemp=gather(vtemp);
    clear psi_t_gpu
end
Mode_cv=sqrt(sum(diag(stemp).^2));
Mode_New=Mode_New*Mode_cv;
sWeight{Nsites+1}=stemp*vtemp'/Mode_cv;
A{Nsites} = reshape(utemp*sWeight{Nsites+1},[chil,chid1,chid2,chir]);
sWeight{Nsites+1}=1;
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%shrew selection right-left sweep PHYSICAL REVIEW LETTERS 130, 246402 (2023)
function [L_here,A_ex,C_ex,test]=shrewd_selection_RL(A,W,L,M1,M2,R,OPTS)
%index order
%     __4       1__
%LOrh=|_3  ROrh=2_|
%     |_2       3_|
%     |_1       4_|
if OPTS.shrewdepsilon<1e-6 && strcmp(OPTS.Dev,'GPU single')
    OPTS.shrewdepsilon=1e-6;
elseif OPTS.shrewdepsilon<1e-8 && strcmp(OPTS.Dev,'GPU double')
    OPTS.shrewdepsilon=1e-8;
end
chil = size(A,1);chidl1=size(A,2);chidl2=size(A,3);chi0=size(A,4);
chidr1=size(W,2);chidr2=size(W,3);chir = size(W,4);
chidl=chidl1*chidl2;chidr=chidr1*chidr2;
[~,~,vtemp] = svd(reshape(W,[chi0,chidr*chir]),'econ');
AAdag=reshape(eye(chil*chidl)-reshape(ncon({A,conj(A)},{[-1,-2,-3,1],[-4,-5,-6,1]}),...
    [chil*chidl,chil*chidl]),[chil,chidl,chil,chidl1,chidl2]);
BBdag=reshape(eye(chir*chidr)-vtemp*vtemp',[chidr1,chidr2,chir,chidr,chir]);clear vtemp;
omega=size(M2,1);
R0=ncon({M2,R,W},{[-2,2,-3,3],[2,-5,1],[-1,3,-4,1]});clear M2 R;
L0=ncon({M1,L,A},{[2,-4,-2,3],[2,-1,1],[1,3,-3,-5]});
R_orh=ncon({R0,BBdag},{[-1,-2,3,2,1],[3,2,1,-3,-4]});clear BBdag R0;
[utemp,stemp,~] = svd(reshape(R_orh,[chi0,omega*chidr*chir]),'econ');
chi1=size(utemp,2);
L_orh = ncon({utemp*stemp,L0,AAdag},{[1,-4],[2,3,4,-3,1],[-1,-2,2,3,4]});clear utemp stemp;
[utemp,stemp,~] = svd(reshape(L_orh,[chil*chidl*omega,chi1]),'econ');clear L_orh;
DD=floor(chi1/omega);
L_orh_tr=reshape(utemp(:,1:DD)*stemp(1:DD,1:DD),[chil,chidl,omega,DD]);clear utemp stemp;
%get Apre
[utemp,stemp,~] = svd(reshape(L_orh_tr,[chil*chidl,omega*DD]),'econ');clear L_orh_tr;
chitemp = sum(diag(stemp)>OPTS.shrewdepsilon);
A_pre=reshape(utemp(:,1:chitemp),[chil,chidl1,chidl2,chitemp]);clear utemp stemp;
%optinal make sure Apre+U=0
A_pre=ncon({AAdag,A_pre},{[-1,-2,1,2,3],[1,2,3,-3]});clear AAdag;
[utemp,stemp,~] = svd(reshape(A_pre,[chil*chidl,chitemp]),'econ');
chitemp = sum(diag(stemp)>OPTS.shrewdepsilon);
A_pre=reshape(utemp(:,1:chitemp),[chil,chidl1,chidl2,chitemp]);clear utemp stemp;
test=sum(sum(abs(ncon({conj(A_pre),A},{[1,2,3,-1],[1,2,3,-2]}))));
% if test>1e-4
%     test
%     "Warnning: RL shrewd error"
% end
C_orh=ncon({conj(A_pre),L0,R_orh},{[1,2,3,-1],[1,2,3,5,4],[4,5,-2,-3]});clear L0 R_orh;
[utemp,~,~] = svd(reshape(C_orh,[chitemp,chidr*chir]),'econ');clear C_orh;
chitemp = min(max(OPTS.chimax-chi0,0),size(utemp,2));
A_tr=ncon({A_pre,utemp(:,1:chitemp)},{[-1,-2,-3,1],[1,-4]});clear utemp;
A_ex=zeros(chil,chidl1,chidl2,chitemp+chi0);
A_ex(:,:,:,1:chi0)=A;A_ex(:,:,:,chi0+1:chitemp+chi0)=A_tr;
C_ex=ncon({conj(A_ex),A,W},{[1,2,3,-1],[1,2,3,4],[4,-2,-3,-4]});clear W;
L_here=ncon({L,M1,A_ex,conj(A_ex)},{[2,1,4],[2,-1,3,5],[4,5,6,-3],[1,3,6,-2]});
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%shrew selection left-right sweep PHYSICAL REVIEW LETTERS 130, 246402 (2023)
function [R_here,C_ex,B_ex,test]=shrewd_selection_LR(W,B,L,M1,M2,R,OPTS)
%index order
%     __4       1__
%LOrh=|_3  ROrh=2_|
%     |_2       3_|
%     |_1       4_|
if OPTS.shrewdepsilon<1e-6 && strcmp(OPTS.Dev,'GPU single')
    OPTS.shrewdepsilon=1e-6;
elseif OPTS.shrewdepsilon<1e-8 && strcmp(OPTS.Dev,'GPU double')
    OPTS.shrewdepsilon=1e-8;
end
chil = size(W,1);chidl1=size(W,2);chidl2=size(W,3);chi0=size(W,4);
chidr1=size(B,2);chidr2=size(B,3);chir = size(B,4);
chidl=chidl1*chidl2;chidr=chidr1*chidr2;
[utemp,~,~] = svd(reshape(W,[chil*chidl,chi0]),'econ');
AAdag=reshape(eye(chil*chidl)-utemp*utemp',[chil,chidl,chil,chidl1,chidl2]);
BBdag=reshape(eye(chir*chidr)-reshape(ncon({B,conj(B)},{[1,-4,-5,-6],[1,-1,-2,-3]}),...
    [chir*chidr,chir*chidr]),[chidr1,chidr2,chir,chidr,chir]);clear vtemp;
omega=size(M2,1);
R0=ncon({M2,R,B},{[-2,2,-3,3],[2,-5,1],[-1,3,-4,1]});
L0=ncon({M1,L,W},{[2,-4,-2,3],[2,-1,1],[1,3,-3,-5]});clear M1 L;
L_orh = ncon({L0,AAdag},{[1,2,3,-3,-4],[-1,-2,1,2,3]});clear AAdag L0;
[~,stemp,vtemp] = svd(reshape(L_orh,[chil*chidl*omega,chi0]),'econ');
chi1=size(stemp,1);
R_orh = ncon({stemp*vtemp',R0,BBdag},{[-1,1],[1,-2,4,3,2],[4,3,2,-3,-4]});clear vtemp stemp;
[~,stemp,vtemp] = svd(reshape(R_orh,[chi1,omega*chidr*chir]),'econ');clear R_orh;
DD=floor(chi1/omega);
R_orh_tr=reshape(stemp(1:DD,1:DD)*vtemp(:,1:DD)',[DD,omega,chidr,chir]);clear vtemp stemp;
%get Bpre
[~,stemp,vtemp] = svd(reshape(R_orh_tr,[DD*omega,chidr*chir]),'econ');clear R_orh_tr;
chitemp = sum(diag(stemp)>OPTS.shrewdepsilon);
B_pre=reshape(vtemp(:,1:chitemp)',[chitemp,chidr1,chidr2,chir]);clear vtemp stemp;
%optinal make sure Apre+U=0
B_pre=ncon({BBdag,B_pre},{[3,2,1,-2,-3],[-1,3,2,1]});clear BBdag;
[~,stemp,vtemp] = svd(reshape(B_pre,[chitemp,chidr*chir]),'econ');
chitemp = sum(diag(stemp)>OPTS.shrewdepsilon);
B_pre=reshape(vtemp(:,1:chitemp)',[chitemp,chidr1,chidr2,chir]);clear vtemp stemp;
test=sum(sum(abs(ncon({B,conj(B_pre)},{[-1,3,2,1],[-2,3,2,1]}))));
% if test>1e-4
%     test
%     "Warnning: LR shrewd error"
% end
C_orh=ncon({L_orh,R0,conj(B_pre)},{[-1,-2,2,1],[1,2,5,4,3],[-3,5,4,3]});clear R0 L_orh;
[~,~,vtemp] = svd(reshape(C_orh,[chil*chidl,chitemp]),'econ');clear C_orh;
chitemp = min(max(OPTS.chimax-chi0,0),size(vtemp,2));
B_tr=ncon({vtemp(:,1:chitemp)',B_pre},{[-1,1],[1,-2,-3,-4]});clear vtemp;
B_ex=zeros(chitemp+chi0,chidr1,chidr2,chir);
B_ex(1:chi0,:,:,:)=B;B_ex(chi0+1:chitemp+chi0,:,:,:)=B_tr;
C_ex=ncon({W,B,conj(B_ex)},{[-1,-2,-3,4],[4,3,2,1],[-4,3,2,1]});clear W;
R_here = ncon({M2,R,B_ex,conj(B_ex)},{[-1,2,3,5],[2,1,4],[-3,5,6,4],[-2,3,6,1]});

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function psi = doApply_twosite(psi,L,M1,M2,R)
% applies the superblock MPO to the state
psi = reshape(ncon({reshape(psi,[size(L,3),size(M1,4),size(M1,4),size(M2,4),size(M2,4),size(R,3)]),L,M1,M2,R},...
    {[1,3,-3,5,-5,6],[2,-1,1],[2,4,-2,3],[4,7,-4,5],[7,-6,6]}),...
    [size(L,3)*size(M1,4)*size(M1,4)*size(M2,4)*size(M2,4)*size(R,3),1]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function psi = doApply_onesite(psi,L,M,R)
% applies the superblock MPO to the state
psi = reshape(ncon({reshape(psi,[size(L,3),size(M,4),size(M,4),size(R,3)]),L,M,R},...
    {[1,3,-3,5],[2,-1,1],[2,4,-2,3],[4,-4,5]}),[size(L,2)*size(M,4)*size(M,4)*size(R,2),1]);


%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function psi = doApply_connect(psi,L,R)
% applies the superblock MPO to the state
psi = reshape(ncon({reshape(psi,[size(L,3),size(R,3)]),L,R},...
    {[1,2],[3,-1,1],[3,-2,2]}),[size(L,2)*size(R,2),1]);

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function [psivec] = Evol_kry(psivec,OPTS,dt,linFunct,functArgs)
% function for computing the smallest algebraic eigenvalue and eigenvector
% of the linear function 'linFunct' using a Lanczos method. Maximum
% iterations are specified by 'OPTS.maxit' and the dimension of Krylov
% space is specified by 'OPTS.krydim'. Input 'functArgs' is an array of
% optional arguments passed to 'linFunct'.
if norm(psivec) == 0
    psivec = rand(length(psivec),1,class(psivec));
end
krydim=min(OPTS.krydim,length(psivec));
psi = zeros(numel(psivec),krydim+1,class(psivec));

if OPTS.method==1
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
elseif OPTS.method==2
    A = zeros(krydim,krydim);
    psi(:,1) = psivec(:)/norm(psivec);
    for p = 2:krydim+1
        psi(:,p) = linFunct(psi(:,p-1),functArgs{(1:length(functArgs))});
        for g = max(1,p-2):1:p-2
            A(p-1,g) = dot(psi(:,p),psi(:,g));
            A(g,p-1) = conj(A(p-1,g));
        end
        A(p-1,p-1) = dot(psi(:,p),psi(:,p-1));
        for g = max(1,p-2):1:p-1
            psi(:,p) = psi(:,p) - dot(psi(:,g),psi(:,p))*psi(:,g);
            psi(:,p) = psi(:,p)/max(norm(psi(:,p)),1e-16);
        end
    end
    
    U_t=expm(dt*A(1:krydim,1:krydim));
    Psi_t=U_t(:,1)*norm(psivec);
    psivec = psi(:,1:krydim)*Psi_t;
else
    'Warning: Undefine the method'
end