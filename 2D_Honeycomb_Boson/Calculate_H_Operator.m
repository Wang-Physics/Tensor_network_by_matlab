function [Inter,Xminus,Number] = Calculate_H_Operator(n)
%UNTITLED2 此处提供此函数的摘要
%   此处提供详细说明
Inter=zeros(n,n);
Xminus=zeros(n,n);
Number=zeros(n,n);
for i=1:n-1
    Inter(i,i)=(i-1)*(i-2);
    Number(i,i)=(i-1);
    Xminus(i,i+1)=sqrt(i);
end
Inter(n,n)=(n-1)*(n-2);
Number(n,n)=(n-1);
end