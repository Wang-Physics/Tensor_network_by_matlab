function [Twosite_correlation] = DMRG_TwoSiteObservation(A,sWeight,Oper)
%UNTITLED8 此处提供此函数的摘要
%   此处提供详细说明
Site_number=length(A);
Twosite_correlation=zeros(Site_number,Site_number);

for Sele_site=1:Site_number
    Twosite_correlation(Sele_site,Sele_site)=ncon({A{Sele_site},Oper'*Oper,conj(A{Sele_site}), ...
        sWeight{Sele_site+1},conj(sWeight{Sele_site+1})},{[1,2,4],[3,2],[1,3,5],[4,6],[5,6]});
    
    Psi=ncon({A{Sele_site},Oper,conj(A{Sele_site})},{[1,2,-1],[3,2],[1,3,-2]});
    for j=Sele_site+1:Site_number
        Twosite_correlation(j,Sele_site)=ncon({Psi,A{j},Oper',conj(A{j}),sWeight{j+1},conj(sWeight{j+1})},{[1,4],[1,2,5],[3,2],[4,3,6],[5,7],[6,7]});
        Psi=ncon({Psi,A{j},conj(A{j})},{[1,2],[1,3,-1],[2,3,-2]});
    end
end
end