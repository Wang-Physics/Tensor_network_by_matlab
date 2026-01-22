function [Str_single] = Add_FC_Boson(Structure,f)
Str_single={};
for i=1:Structure.Ny_sites
    for j=1:Structure.Nx_sites
        index=Structure.Spatial_index(j,i);
        Str_single{end+1,1}=f;
        Str_single{end,2}='Nf';Str_single{end,3}=index;Str_single{end,4}='Boson';
    end
end