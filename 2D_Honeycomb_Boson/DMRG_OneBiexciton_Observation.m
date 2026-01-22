function [Onesite] = DMRG_OneBiexciton_Observation(A,sWeight,Oper,Structure)
%UNTITLED8 此处提供此函数的摘要
%   此处提供详细说明
Site_number=size(Structure.Bi_site,1);
Onesite=zeros(1,Site_number);
for k = 1:Site_number
    indexl=Structure.Bi_connection{k}(1);
    indexr=Structure.Bi_connection{k}(2);
    Sele_sitel=min(indexl,indexr);Sele_siter=max(indexl,indexr);
    Psi=ncon({A{Sele_siter},Oper,conj(A{Sele_siter}),sWeight{Sele_siter+1},conj(sWeight{Sele_siter+1})},...
        {[-1,4,2],[5,4],[-2,5,3],[2,1],[3,1]});
    for j=Sele_siter-1:-1:Sele_sitel
        if j>Sele_sitel
            Psi=ncon({A{j},conj(A{j}),Psi},{[-1,3,1],[-2,3,2],[1,2]});
        else
            Onesite(k)=ncon({A{Sele_sitel},Oper,conj(A{Sele_sitel}),Psi},{[1,2,4],[3,2],[1,3,5],[4,5]});
        end
    end
end
end