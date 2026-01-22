function [Str_single] = Add_H_2DHC_Boson(Structure,t,U,mu,PBCs,h)
Str_single={};
if mu~=0
    for i=1:Structure.Ny_sites
        for j=1:Structure.Nx_sites
            index=Structure.Spatial_index(j,i);
            Str_single{end+1,1}=mu;
            Str_single{end,2}='N';Str_single{end,3}=index;Str_single{end,4}='Boson';
        end
    end
end
%% Nearest-bulk
for i=1:Structure.Ny_sites
    for j=1:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+1,i);
        Str_single{end+1,1}=t(1);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(1));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(2);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
%%along y direction band
for i=1:2:Structure.Ny_sites-1
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j,i+1);
        Str_single{end+1,1}=t(1);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(1));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(2);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
for i=2:2:Structure.Ny_sites-1
    for j=1:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j,i+1);
        Str_single{end+1,1}=t(1);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(1));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(2);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
%%%Boundary condition
if strcmp(PBCs.x,'On')
    for i=1:Structure.Ny_sites
        index_l=Structure.Spatial_index(1,i);
        index_r=Structure.Spatial_index(Structure.Nx_sites,i);
        Str_single{end+1,1}=t(1);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(1));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(2);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.y,'On')
    for j=1:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,1);
        index_r=Structure.Spatial_index(j,Structure.Ny_sites);
        Str_single{end+1,1}=t(1);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(1));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(2);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if h~=0
    for i=1:Structure.Ny_sites
        for j=1:Structure.Nx_sites-1
            index_l=Structure.Spatial_index(j,i);
            index_r=Structure.Spatial_index(j+1,i);
            Str_single{end+1,1}=h;
            Str_single{end,2}='A';Str_single{end,3}=index_l;
            Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
            Str_single{end+1,1}=h;
            Str_single{end,2}='Adag';Str_single{end,3}=index_l;
            Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        end
    end
    %%along y direction band
    for i=1:2:Structure.Ny_sites-1
        for j=2:2:Structure.Nx_sites
            index_l=Structure.Spatial_index(j,i);
            index_r=Structure.Spatial_index(j,i+1);
            Str_single{end+1,1}=h;
            Str_single{end,2}='A';Str_single{end,3}=index_l;
            Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
            Str_single{end+1,1}=h;
            Str_single{end,2}='Adag';Str_single{end,3}=index_l;
            Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        end
    end
    for i=2:2:Structure.Ny_sites-1
        for j=1:2:Structure.Nx_sites
            index_l=Structure.Spatial_index(j,i);
            index_r=Structure.Spatial_index(j,i+1);
            Str_single{end+1,1}=h;
            Str_single{end,2}='A';Str_single{end,3}=index_l;
            Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
            Str_single{end+1,1}=h;
            Str_single{end,2}='Adag';Str_single{end,3}=index_l;
            Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        end
    end
    %%%Boundary condition
    if strcmp(PBCs.x,'On')
        for i=1:Structure.Ny_sites
            index_l=Structure.Spatial_index(1,i);
            index_r=Structure.Spatial_index(Structure.Nx_sites,i);
            Str_single{end+1,1}=h;
            Str_single{end,2}='A';Str_single{end,3}=index_l;
            Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
            Str_single{end+1,1}=h;
            Str_single{end,2}='Adag';Str_single{end,3}=index_l;
            Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        end
    end
    if strcmp(PBCs.y,'On')
        for j=1:2:Structure.Nx_sites
            index_l=Structure.Spatial_index(j,1);
            index_r=Structure.Spatial_index(j,Structure.Ny_sites);
            Str_single{end+1,1}=h;
            Str_single{end,2}='A';Str_single{end,3}=index_l;
            Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
            Str_single{end+1,1}=h;
            Str_single{end,2}='Adag';Str_single{end,3}=index_l;
            Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        end
    end
end
%% Second neighber-bulk
%----
for i=1:2:Structure.Ny_sites
    for j=1:2:Structure.Nx_sites-2
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+2,i);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(j,i+1);
        index_r=Structure.Spatial_index(j+2,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites-2
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+2,i);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(j,i+1);
        index_r=Structure.Spatial_index(j+2,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
%left-up
for i=1:2:Structure.Ny_sites-1
    for j=1:2:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+1,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+1,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
for i=2:2:Structure.Ny_sites-1
    for j=1:2:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+1,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+1,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
%right-up
for i=1:2:Structure.Ny_sites-1
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j-1,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=3:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j-1,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
for i=2:2:Structure.Ny_sites-1
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j-1,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=3:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j-1,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.x,'On')
    for i=1:2:Structure.Ny_sites
        index_l=Structure.Spatial_index(Structure.Nx_sites-1,i);
        index_r=Structure.Spatial_index(1,i);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites,i);
        index_r=Structure.Spatial_index(2,i);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites-1,i+1);
        index_r=Structure.Spatial_index(1,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites,i+1);
        index_r=Structure.Spatial_index(2,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for i=1:2:Structure.Ny_sites-1
        index_l=Structure.Spatial_index(1,i);
        index_r=Structure.Spatial_index(Structure.Nx_sites,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites,i);
        index_r=Structure.Spatial_index(1,i+1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for i=2:2:Structure.Ny_sites-1
        index_l=Structure.Spatial_index(1,i);
        index_r=Structure.Spatial_index(Structure.Nx_sites,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites,i);
        index_r=Structure.Spatial_index(1,i+1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.y,'On')
    for j=1:2:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,Structure.Ny_sites);
        index_r=Structure.Spatial_index(j+1,1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites-1
        index_l=Structure.Spatial_index(j,Structure.Ny_sites);
        index_r=Structure.Spatial_index(j+1,1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,Structure.Ny_sites);
        index_r=Structure.Spatial_index(j-1,1);
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=3:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,Structure.Ny_sites);
        index_r=Structure.Spatial_index(j-1,1);
        Str_single{end+1,1}=t(2);
        Str_single{end,2}='A';Str_single{end,3}=index_l;
        Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=conj(t(2));
        Str_single{end,2}='Adag';Str_single{end,3}=index_l;
        Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        Str_single{end+1,1}=U(3);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.y,'On') && strcmp(PBCs.x,'On')
    index_l=Structure.Spatial_index(Structure.Nx_sites,Structure.Ny_sites);
    index_r=Structure.Spatial_index(1,1);
    Str_single{end+1,1}=t(2);
    Str_single{end,2}='A';Str_single{end,3}=index_l;
    Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    Str_single{end+1,1}=conj(t(2));
    Str_single{end,2}='Adag';Str_single{end,3}=index_l;
    Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    Str_single{end+1,1}=U(3);
    Str_single{end,2}='N';Str_single{end,3}=index_l;
    Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

    index_l=Structure.Spatial_index(1,Structure.Ny_sites);
    index_r=Structure.Spatial_index(Structure.Nx_sites,1);
    Str_single{end+1,1}=t(2);
    Str_single{end,2}='A';Str_single{end,3}=index_l;
    Str_single{end,4}='Adag';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    Str_single{end+1,1}=conj(t(2));
    Str_single{end,2}='Adag';Str_single{end,3}=index_l;
    Str_single{end,4}='A';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    Str_single{end+1,1}=U(3);
    Str_single{end,2}='N';Str_single{end,3}=index_l;
    Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
end
%% 'Third neighber'
for i=1:2:Structure.Ny_sites-1
    for j=1:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites-2
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+2,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        index_l=Structure.Spatial_index(j+2,i);
        index_r=Structure.Spatial_index(j,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
for i=2:2:Structure.Ny_sites-1
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=1:2:Structure.Nx_sites-2
        index_l=Structure.Spatial_index(j,i);
        index_r=Structure.Spatial_index(j+2,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
        index_l=Structure.Spatial_index(j+2,i);
        index_r=Structure.Spatial_index(j,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.x,'On')
    for i=1:2:Structure.Ny_sites-1
        index_l=Structure.Spatial_index(2,i);
        index_r=Structure.Spatial_index(Structure.Nx_sites,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites,i);
        index_r=Structure.Spatial_index(2,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for i=2:2:Structure.Ny_sites-1
        index_l=Structure.Spatial_index(1,i);
        index_r=Structure.Spatial_index(Structure.Nx_sites-1,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(Structure.Nx_sites-1,i);
        index_r=Structure.Spatial_index(1,i+1);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.y,'On')
    for j=1:2:Structure.Nx_sites-2
        index_l=Structure.Spatial_index(j,1);
        index_r=Structure.Spatial_index(j+2,Structure.Ny_sites);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

        index_l=Structure.Spatial_index(j+2,1);
        index_r=Structure.Spatial_index(j,Structure.Ny_sites);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
    for j=2:2:Structure.Nx_sites
        index_l=Structure.Spatial_index(j,1);
        index_r=Structure.Spatial_index(j,Structure.Ny_sites);
        Str_single{end+1,1}=U(4);
        Str_single{end,2}='N';Str_single{end,3}=index_l;
        Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
    end
end
if strcmp(PBCs.x,'On') && strcmp(PBCs.y,'On')
    index_l=Structure.Spatial_index(1,1);
    index_r=Structure.Spatial_index(Structure.Nx_sites-1,Structure.Ny_sites);
    Str_single{end+1,1}=U(4);
    Str_single{end,2}='N';Str_single{end,3}=index_l;
    Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';

    index_l=Structure.Spatial_index(Structure.Nx_sites-1,1);
    index_r=Structure.Spatial_index(1,Structure.Ny_sites);
    Str_single{end+1,1}=U(4);
    Str_single{end,2}='N';Str_single{end,3}=index_l;
    Str_single{end,4}='N';Str_single{end,5}=index_r;Str_single{end,6}='Boson';
end