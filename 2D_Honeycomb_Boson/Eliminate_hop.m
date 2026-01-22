function [Result] = Eliminate_hop(Bi_connection,Corre_ex,Corre_Bi,site)
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here
N_dis=diag(Corre_ex);
Bi_N_dis=Corre_Bi{1};
Corre_Biex=Corre_Bi{2};
Corre_BieN=Corre_Bi{4};
N_Bi_ex_site=length(Bi_connection);
l_site0=Bi_connection{site}(1);r_site0=Bi_connection{site}(1);
Result=size(2,N_Bi_ex_site);
for i=1:N_Bi_ex_site
    l_site=Bi_connection{i}(1);r_site=Bi_connection{i}(2);
    Result(1,i)=Corre_Biex(i)-Corre_ex(l_site0,l_site)*Corre_ex(r_site0,r_site);
    Result(2,i)=Bi_N_dis(i)-N_dis(l_site)*N_dis(r_site);
    Result(3,i)=Corre_BieN(i)-Bi_N_dis(site)*Bi_N_dis(i);
end
end