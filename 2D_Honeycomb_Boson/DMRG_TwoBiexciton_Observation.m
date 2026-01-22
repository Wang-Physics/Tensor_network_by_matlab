function [Twosite_correlation] = DMRG_TwoBiexciton_Observation(A,sWeight,Oper,Structure,Dev)
%UNTITLED8 此处提供此函数的摘要
%   此处提供详细说明
Site_number=size(Structure.Bi_site,1);
Twosite_correlation=zeros(Site_number,Site_number);
Operator={};
if strcmp(Dev,'CPU')
    Operator{1}=Oper;Operator{2}=Oper;
    Operator{3}=Oper';Operator{4}=Oper';
else
    Oper_gpu=gpuArray(Oper);
    Operator{1}=gpuArray(Oper);Operator{2}=gpuArray(Oper);
    Operator{3}=gpuArray(Oper');Operator{4}=gpuArray(Oper');
end
if strcmp(Dev,'CPU')
    for Sele_site = 1:Site_number
        indexl0=Structure.Bi_connection{Sele_site}(1);
        indexr0=Structure.Bi_connection{Sele_site}(2);
        initial=[indexl0,indexr0];
        for k=Sele_site+1:Site_number
            indexl=Structure.Bi_connection{k}(1);
            indexr=Structure.Bi_connection{k}(1);
            [Y,I]=sort([initial,indexl,indexr]);
            Sele_sitel=Y(1);Sele_siter=Y(4);
            if Y(2)==Y(3)
                Psi=ncon({A{Sele_siter},Operator{I(4)},conj(A{Sele_siter}),sWeight{Sele_siter+1},conj(sWeight{Sele_siter+1})},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(2) && j>Sele_sitel
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(2)
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,Oper'*Oper,conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=A{Sele_sitel};
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Operator{I(1)},conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            elseif Y(1)==Y(2)
                A_gpu=A{Sele_siter};sWeight_gpu=sWeight{Sele_siter+1};
                Psi=ncon({A_gpu,Operator{I(4)},conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(3) && j>Sele_sitel
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(3)
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,Operator{I(3)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=A{Sele_sitel};
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Oper'*Oper,conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            elseif Y(3)==Y(4)
                A_gpu=A{Sele_siter};sWeight_gpu=sWeight{Sele_siter+1};
                Psi=ncon({A_gpu,Oper'*Oper,conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(2) && j>Sele_sitel
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(2)
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,Operator{I(2)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=A{Sele_sitel};
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Operator{I(1)},conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            else
                A_gpu=A{Sele_siter};sWeight_gpu=sWeight{Sele_siter+1};
                Psi=ncon({A_gpu,Operator{I(4)},conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(3) && j~=Y(2) && j>Sele_sitel
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(3)
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,Operator{I(3)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    elseif j==Y(2)
                        A_gpu=A{j};
                        Psi=ncon({A_gpu,Operator{I(2)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=A{Sele_sitel};
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Operator{I(1)},conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            end
        end
        k=Sele_site;
        Sele_sitel=min(initial);Sele_siter=max(initial);
        A_gpu=A{Sele_siter};sWeight_gpu=sWeight{Sele_siter+1};
        Psi=ncon({A_gpu,Oper'*Oper,conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
            {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
        for j=Sele_siter-1:-1:Sele_sitel
            if j>Sele_sitel
                A_gpu=A{j};
                Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
            else
                A_gpu=A{Sele_sitel};
                Twosite_correlation(k,k)=ncon({A_gpu,Oper'*Oper,conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
            end
        end
    end
else
    for Sele_site = 1:Site_number
        indexl0=Structure.Bi_connection{Sele_site}(1);
        indexr0=Structure.Bi_connection{Sele_site}(2);
        initial=[indexl0,indexr0];
        for k=Sele_site+1:Site_number
            indexl=Structure.Bi_connection{k}(1);
            indexr=Structure.Bi_connection{k}(1);
            [Y,I]=sort([initial,indexl,indexr]);
            Sele_sitel=Y(1);Sele_siter=Y(4);
            if Y(2)==Y(3)
                A_gpu=gpuArray(A{Sele_siter});sWeight_gpu=gpuArray(sWeight{Sele_siter+1});
                Psi=ncon({A_gpu,gpuArray(Operator{I(4)}),conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(2) && j>Sele_sitel
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(2)
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,Oper_gpu'*Oper_gpu,conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=gpuArray(A{Sele_sitel});
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Operator{I(1)},conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            elseif Y(1)==Y(2)
                A_gpu=gpuArray(single(A{Sele_siter}));sWeight_gpu=gpuArray(single(sWeight{Sele_siter+1}));
                Psi=ncon({A_gpu,Operator{I(4)},conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(3) && j>Sele_sitel
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(3)
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,Operator{I(3)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=gpuArray(A{Sele_sitel});
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Oper_gpu'*Oper_gpu,conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            elseif Y(3)==Y(4)
                A_gpu=gpuArray(A{Sele_siter});sWeight_gpu=gpuArray(sWeight{Sele_siter+1});
                Psi=ncon({A_gpu,Oper_gpu'*Oper_gpu,conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(2) && j>Sele_sitel
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(2)
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,Operator{I(2)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=gpuArray(A{Sele_sitel});
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Operator{I(1)},conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            else
                A_gpu=gpuArray(A{Sele_siter});sWeight_gpu=gpuArray(sWeight{Sele_siter+1});
                Psi=ncon({A_gpu,Operator{I(4)},conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
                    {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
                for j=Sele_siter-1:-1:Sele_sitel
                    if j~=Y(3) && j~=Y(2) && j>Sele_sitel
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
                    elseif j==Y(3)
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,Operator{I(3)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    elseif j==Y(2)
                        A_gpu=gpuArray(A{j});
                        Psi=ncon({A_gpu,Operator{I(2)},conj(A_gpu),Psi},{[-1,4,1],[3,4],[-2,3,2],[1,2]});
                    else
                        A_gpu=gpuArray(A{Sele_sitel});
                        Twosite_correlation(k,Sele_site)=ncon({A_gpu,Operator{I(1)},conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
                        Twosite_correlation(Sele_site,k)=conj(Twosite_correlation(k,Sele_site));
                    end
                end
            end
        end
        k=Sele_site;
        Sele_sitel=min(initial);Sele_siter=max(initial);
        A_gpu=gpuArray(A{Sele_siter});sWeight_gpu=gpuArray(sWeight{Sele_siter+1});
        Psi=ncon({A_gpu,Oper_gpu'*Oper_gpu,conj(A_gpu),sWeight_gpu,conj(sWeight_gpu)},...
            {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
        for j=Sele_siter-1:-1:Sele_sitel
            if j>Sele_sitel
                A_gpu=gpuArray(A{j});
                Psi=ncon({A_gpu,conj(A_gpu),Psi},{[-1,3,1],[-2,3,2],[1,2]});
            else
                A_gpu=gpuArray(A{Sele_sitel});
                Twosite_correlation(k,k)=ncon({A_gpu,Oper_gpu'*Oper_gpu,conj(A_gpu),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
            end
        end
    end
end
end