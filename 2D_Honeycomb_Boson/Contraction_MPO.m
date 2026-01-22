function [Total_MPO] = Contraction_MPO(Str_single,display)
Nsites=size(Str_single,2);
%Main program
%% From left to right
left_number=1;left_index={1:size(Str_single,1)};
Total_MPO={};
for loop=1:Nsites-2
    new_left_number=0;
    new_left_index={};
    Mid_A={};
    for kk=1:left_number
        A=categorical(Str_single(left_index{kk},loop));
        category=categories(A);
        for mm=1:length(category)
            new_left_number=new_left_number+1;
            Mid_A{kk,new_left_number}=category{mm};
            site=strcmp(Str_single(left_index{kk},loop),category{mm});
            new_left_index{new_left_number}=left_index{kk}(site==1);
        end
    end
    Total_MPO{loop}=Mid_A;
    left_number=new_left_number;
    left_index=new_left_index;
end
Mid_A={};
for kk=1:left_number
    right_site=left_index{kk};
    for mm=1:length(right_site)
        Mid_A{kk,right_site(mm)}=Str_single{right_site(mm),Nsites-1};
    end
end
Total_MPO{Nsites-1}=Mid_A;
Total_MPO{Nsites}=Str_single(:,Nsites);
%% From right to left
right_number=1;right_index={1};
for loop=Nsites:-1:2
    Mid_A=Total_MPO{loop};
    [index_single] = Find_empyty(Mid_A);
    Mid_A_next=Total_MPO{loop-1};
    [index_single_next] = Find_empyty(Mid_A_next);
    index_single=sum(index_single,2);
    new_right_index={};
    new_A={};
    for kk=1:right_number
        Str_single_site=Mid_A(:,right_index{kk});
        [index_matrix] = Find_empyty(Str_single_site);
        index_matrix=sum(index_matrix,2);
        nonzeros_site=find(index_matrix==1);
        find_single_row=[];find_nonsingle_row=[];
        for mm=1:length(nonzeros_site)
            if index_single(nonzeros_site(mm))==1
                find_single_row(end+1)=nonzeros_site(mm);
            else
                find_nonsingle_row(end+1)=nonzeros_site(mm);
            end
        end
        Str_single_site=Mid_A(find_single_row,right_index{kk});
        [index_matrix] = Find_empyty(Str_single_site);
        A=categorical(Str_single_site(index_matrix==1));
        category=categories(A);
        for mm=1:length(category)
            site=strcmp(Str_single_site,category{mm});
            [x,y]=find(site==1);
            compiled_x=[];row_next_all=[];
            for jj=1:length(x)
                row_here=find(index_single_next(:,find_single_row(x(jj)))==1);
                if isempty(find(row_next_all==row_here))
                    row_next_all(end+1)=row_here;
                    compiled_x(end+1)=find_single_row(x(jj));
                else
                    new_A{find_single_row(x(jj)),kk}=category{mm};
                    new_right_index{find_single_row(x(jj))}=find_single_row(x(jj));
                end
            end
            new_A{min(compiled_x),kk}=category{mm};
            new_right_index{min(compiled_x)}=compiled_x;
        end

        Str_nonsingle_site=Mid_A(find_nonsingle_row,right_index{kk});
        [index_matrix] = Find_empyty(Str_nonsingle_site);
        [x,y]=find(index_matrix==1);
        for mm=1:length(x)
            new_A{find_nonsingle_row(x(mm)),kk}=...
                Str_nonsingle_site{x(mm),y(mm)};
            new_right_index{find_nonsingle_row(x(mm))}=find_nonsingle_row(x(mm));
        end
    end
    [index_matrix] = Find_empyty(new_A);
    row_index=sum(index_matrix,2);
    Total_MPO{loop}=new_A(row_index>0,:);
    right_number=size(Total_MPO{loop},1);
    right_index=new_right_index(row_index>0);
%     Number=0;
%     for i=1:length(right_index)
%         Number=Number+length(right_index{i});
%     end
end
if strcmp(display,'Display size')
    for loop=1:Nsites
        size(Total_MPO{loop})
    end
elseif strcmp(display,'Display all')
    for loop=1:Nsites
        Total_MPO{loop}
    end
end

end