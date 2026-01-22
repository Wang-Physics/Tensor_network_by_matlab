function [Result,Result_re] = Apply_MPO(A,sWeight,Nsites,MPOL,MPOR,MR,Dev)
Result=1;
Result0=1;
for p=1:Nsites
    if strcmp(Dev,'CPU')
        Result=ncon({Result,MPOR{p},MPOL{p},A{p},conj(A{p})},{[1,3,5,7],[3,-2,4,2],[5,-3,6,4],[1,2,-1],[7,6,-4]});

        Result0=ncon({Result0,MPOR{p},A{p},conj(A{p})},{[1,3,5],[3,-2,4,2],[1,2,-1],[5,4,-3]});
    elseif strcmp(Dev,'GPU')
        Result_gpu=gpuArray(Result);MPOR_gpu=gpuArray(MPOR{p});MPOL_gpu=gpuArray(MPOL{p});
        A_gpu=gpuArray(A{p});
        Result_gpu=ncon({Result_gpu,MPOR_gpu,MPOL_gpu,A_gpu,conj(A_gpu)},{[1,3,5,7],[3,-2,4,2],[5,-3,6,4],[1,2,-1],[7,6,-4]});
        Result=gather(Result_gpu);
        
        Result0_gpu=gpuArray(Result0);
        Result0_gpu=ncon({Result0_gpu,MPOR_gpu,A_gpu,conj(A_gpu)},{[1,3,5],[3,-2,4,2],[1,2,-1],[5,4,-3]});
        Result0=gather(Result0_gpu);
    elseif strcmp(Dev,'GPU double')
        Result_gpu=gpuArray(single(Result));MPOR_gpu=gpuArray(single(MPOR{p}));MPOL_gpu=gpuArray(single(MPOL{p}));
        A_gpu=gpuArray(single(A{p}));
        Result_gpu=ncon({Result_gpu,MPOR_gpu,MPOL_gpu,A_gpu,conj(A_gpu)},{[1,3,5,7],[3,-2,4,2],[5,-3,6,4],[1,2,-1],[7,6,-4]});
        Result=double(gather(Result_gpu));
        
        Result0_gpu=gpuArray(single(Result0));
        Result0_gpu=ncon({Result0_gpu,MPOR_gpu,A_gpu,conj(A_gpu)},{[1,3,5],[3,-2,4,2],[1,2,-1],[5,4,-3]});
        Result0=double(gather(Result0_gpu));
    end
end
Result=ncon({Result,sWeight{Nsites+1},sWeight{Nsites+1},MR,MR},{[1,3,5,7],[1,2],[7,6],[3,4,2],[5,6,4]});
Result0=ncon({Result0,sWeight{Nsites+1},sWeight{Nsites+1},MR},{[1,3,5],[1,2],[5,4],[2,3,4]});

Result_re=Result-Result0'*Result0;
end