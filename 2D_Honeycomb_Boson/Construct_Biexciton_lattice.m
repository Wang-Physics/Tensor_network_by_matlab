function [Structure] = Construct_Biexciton_lattice(Structure,PBCs)
%UNTITLED8 此处提供此函数的摘要
Nx=Structure.Nx_sites;Ny=Structure.Ny_sites;
Structure.Bi_site=[];Structure.Bi_connection={};Structure.hole_site={};
Structure.monohole_site={};Structure.mono_site={};
for i=1:Nx
    for j=1:Ny
        Structure.mono_site{end+1}=Structure.Spatial_index(i,j);
        Structure.monohole_site{end+1}=find_mononear_site(i,j,Nx,Ny,Structure.Spatial_index,PBCs);
    end
end
% Nearest-bulk
for i=1:Structure.Ny_sites
    for j=1:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+1,i);
        Structure.Bi_site(end+1,1)=0.5*(Structure.Space_x(index_l)+Structure.Space_x(index_r));
        Structure.Bi_site(end,2)=0.5*(Structure.Space_y(index_l)+Structure.Space_y(index_r));
        Structure.Bi_connection{end+1}=sort([index_l,index_r]);
        Structure.hole_site{end+1}=find_dimer_site([Structure.monohole_site{index_l},...
            Structure.monohole_site{index_r}],[index_l,index_r]);
    end
end
%%along y direction band
for i=1:2:Structure.Ny_sites-1
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j,i+1);
        Structure.Bi_site(end+1,1)=0.5*(Structure.Space_x(index_l)+Structure.Space_x(index_r));
        Structure.Bi_site(end,2)=0.5*(Structure.Space_y(index_l)+Structure.Space_y(index_r));
        Structure.Bi_connection{end+1}=sort([index_l,index_r]);
        Structure.hole_site{end+1}=find_dimer_site([Structure.monohole_site{index_l},...
            Structure.monohole_site{index_r}],[index_l,index_r]);
    end
end
for i=2:2:Structure.Ny_sites-1
    for j=1:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j,i+1);
        Structure.Bi_site(end+1,1)=0.5*(Structure.Space_x(index_l)+Structure.Space_x(index_r));
        Structure.Bi_site(end,2)=0.5*(Structure.Space_y(index_l)+Structure.Space_y(index_r));
        Structure.Bi_connection{end+1}=sort([index_l,index_r]);
        Structure.hole_site{end+1}=find_dimer_site([Structure.monohole_site{index_l},...
            Structure.monohole_site{index_r}],[index_l,index_r]);
    end
end
%%%Boundary condition
if strcmp(PBCs.x,'On')
    for i=1:Structure.Ny_sites
        index_l=Structure.Spatial_index(1,i);
        index_r=Structure.Spatial_index(Structure.Nx_sites,i);
        Structure.Bi_site(end+1,1)=0.5*(Structure.Space_x(index_l)+Structure.Space_x(index_r));
        Structure.Bi_site(end,2)=0.5*(Structure.Space_y(index_l)+Structure.Space_y(index_r));
        Structure.Bi_connection{end+1}=sort([index_l,index_r]);
        Structure.hole_site{end+1}=find_dimer_site([Structure.monohole_site{index_l},...
            Structure.monohole_site{index_r}],[index_l,index_r]);
    end
end
if strcmp(PBCs.y,'On')
    for j=1:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,1);
        index_r=Structure.Spatial_index(j,Structure.Ny_sites);
        Structure.Bi_site(end+1,1)=0.5*(Structure.Space_x(index_l)+Structure.Space_x(index_r));
        Structure.Bi_site(end,2)=0.5*(Structure.Space_y(index_l)+Structure.Space_y(index_r));
        Structure.Bi_connection{end+1}=sort([index_l,index_r]);
        Structure.hole_site{end+1}=find_dimer_site([Structure.monohole_site{index_l},...
            Structure.monohole_site{index_r}],[index_l,index_r]);
    end
end

function [index]=find_dimer_site(index_all,index_site)
index=[];
for i=1:length(index_all)
    index1 = find(index == index_all(i));
    index2 = find(index_site == index_all(i));
    if isempty(index1) && isempty(index2)
        index(end+1)=index_all(i);
    end
end


function [index]=find_mononear_site(i,j,Nx,Ny,Spatial,PBCs)
index=[];
if (mod(i,2)==0 && mod(j,2)==0) || (mod(i,2)==1 && mod(j,2)==1)
    if j==1
        if i==1
            if strcmp(PBCs.x,'On') && strcmp(PBCs.y,'On')
                index(1)=Spatial(Nx,1);index(2)=Spatial(1,Ny);index(3)=Spatial(2,1);
            elseif strcmp(PBCs.y,'On')
                index(1)=Spatial(1,Ny);index(2)=Spatial(2,1);
            elseif strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx,1);index(2)=Spatial(2,1);
            else
                index(1)=Spatial(2,1);
            end
        else
            if strcmp(PBCs.y,'On')
                index(1)=Spatial(i-1,1);index(2)=Spatial(i,Ny);index(3)=Spatial(i+1,1);
            else
                index(1)=Spatial(i-1,1);index(2)=Spatial(i+1,1);
            end
        end
    elseif j==Ny
        if i==Nx
            if strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx-1,Ny);index(2)=Spatial(Nx,Ny-1);index(3)=Spatial(1,Ny);
            else
                index(1)=Spatial(Nx-1,Ny);index(2)=Spatial(Nx,Ny-1);
            end
        else
            index(1)=Spatial(i-1,Ny);index(2)=Spatial(i,Ny-1);index(3)=Spatial(i+1,Ny);
        end
    else
        if i==1
            if strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx,j);index(2)=Spatial(1,j-1);index(3)=Spatial(2,j);
            else
                index(1)=Spatial(1,j-1);index(2)=Spatial(2,j);
            end
        elseif i==Nx
            if strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx-1,j);index(2)=Spatial(Nx,j-1);index(3)=Spatial(1,j);
            else
                index(1)=Spatial(Nx-1,j);index(2)=Spatial(Nx,j-1);
            end
        else
            index(1)=Spatial(i-1,j);index(2)=Spatial(i,j-1);index(3)=Spatial(i+1,j);
        end
    end
else
    if j==Ny
        if i==1
            if strcmp(PBCs.x,'On') && strcmp(PBCs.y,'On')
                index(1)=Spatial(Nx,Ny);index(2)=Spatial(1,1);index(3)=Spatial(2,Ny);
            elseif strcmp(PBCs.y,'On')
                index(1)=Spatial(2,Ny);index(2)=Spatial(1,1);
            elseif strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx,Ny);index(2)=Spatial(2,Ny);
            else
                index(1)=Spatial(2,Ny);
            end
        else
            if strcmp(PBCs.y,'On')
                index(1)=Spatial(i-1,Ny);index(2)=Spatial(i,1);index(3)=Spatial(i+1,Ny);
            else
                index(1)=Spatial(i-1,Ny);index(2)=Spatial(i+1,Ny);
            end
        end
    elseif j==1
        if i==Nx
            if strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx-1,1);index(2)=Spatial(Nx,2);index(3)=Spatial(1,1);
            else
                index(1)=Spatial(Nx-1,1);index(2)=Spatial(Nx,2);
            end
        else
            index(1)=Spatial(i-1,1);index(2)=Spatial(i,2);index(3)=Spatial(i+1,1);
        end
    else
        if i==1
            if strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx,j);index(2)=Spatial(1,j+1);index(3)=Spatial(2,j);
            else
                index(1)=Spatial(1,j+1);index(2)=Spatial(2,j);
            end
        elseif i==Nx
            if strcmp(PBCs.x,'On')
                index(1)=Spatial(Nx-1,j);index(2)=Spatial(Nx,j+1);index(3)=Spatial(1,j);
            else
                index(1)=Spatial(Nx-1,j);index(2)=Spatial(Nx,j+1);
            end
        else
            index(1)=Spatial(i-1,j);index(2)=Spatial(i,j+1);index(3)=Spatial(i+1,j);
        end
    end
end