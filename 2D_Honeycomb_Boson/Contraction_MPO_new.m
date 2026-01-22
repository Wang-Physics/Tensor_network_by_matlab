function [Total_MPO,Str_single,all_coe_fi] = Contraction_MPO_new(Str_single_initial,Nsites,display)
twosite={};
onesite={};
N_items=size(Str_single_initial,1);
for i=1:N_items
    if (Str_single_initial{i,1})~=0
        empty_here=Find_empyty(Str_single_initial(i,:));
        find_where=find(empty_here==1);
        if sum(empty_here)>4
            end_site=size(twosite,1)+1;
            for j=1:length(find_where)
                twosite{end_site,j}=Str_single_initial{i,find_where(j)};
            end
        else
            end_site=size(onesite,1)+1;
            for j=1:length(find_where)
                onesite{end_site,j}=Str_single_initial{i,find_where(j)};
            end
        end
    end
end
all_coe_fi=[1];%All coe
Str_single={};
%Two sites
N_items=size(twosite,1);
if N_items~=0
    compiled_str={};coe_fi=[];New_String={};
    for i=1:N_items
        compiled_here=strcat(twosite{i,2},char(string(twosite{i,3}))...
            ,twosite{i,4},char(string(twosite{i,5})));
        site=strcmp(compiled_str,compiled_here);
        where=find(site==1);
        if isempty(where)
            compiled_str{end+1}=compiled_here;
            coe_fi(end+1)=twosite{i,1};
            end_site=length(coe_fi);
            New_String{end_site,1}=twosite{i,2};
            New_String{end_site,2}=twosite{i,3};
            New_String{end_site,3}=twosite{i,4};
            New_String{end_site,4}=twosite{i,5};
            New_String{end_site,5}=twosite{i,6};
        else
            coe_fi(where)=coe_fi(where)+twosite{i,1};
        end
    end
    index_coe_fi=[];
    for i=1:length(coe_fi)
        coe_here=coe_fi(i);
        where=find(all_coe_fi==coe_here);
        if isempty(where)
            all_coe_fi(end+1)=coe_here;
            index_coe_fi(i)=length(all_coe_fi);
        else
            index_coe_fi(i)=where(1);
        end
    end
    for i=1:length(coe_fi)
        New_String{i,1}=strcat(New_String{i,1},':',char(string(index_coe_fi(i))));
        New_String{i,3}=strcat(New_String{i,3},':',char(string(1)));
    end
    for i=1:length(coe_fi)
        if strcmp(New_String{i,5},'Fermion')
            [Str_single] = Add_Term_Fermion(Str_single,Nsites,New_String{i,2},New_String{i,4},New_String{i,1},New_String{i,3});
        else
            [Str_single] = Add_Term_Boson(Str_single,Nsites,New_String{i,2},New_String{i,4},New_String{i,1},New_String{i,3});
        end
    end
end
%One site
N_items=size(onesite,1);
if N_items~=0
    compiled_str={};coe_fi=[];New_String={};
    for i=1:N_items
        compiled_here=strcat(onesite{i,2},char(string(onesite{i,3})));
        site=strcmp(compiled_str,compiled_here);
        where=find(site, 1);
        if isempty(where)
            compiled_str{end+1}=compiled_here;
            coe_fi(end+1)=onesite{i,1};
            end_site=length(coe_fi);
            New_String{end_site,1}=onesite{i,2};
            New_String{end_site,2}=onesite{i,3};
            New_String{end_site,3}=onesite{i,4};
        else
            coe_fi(where)=coe_fi(where)+onesite{i,1};
        end
    end
    index_coe_fi=[];
    for i=1:length(coe_fi)
        coe_here=coe_fi(i);
        where=find(all_coe_fi==coe_here);
        if isempty(where)
            all_coe_fi(end+1)=coe_here;
            index_coe_fi(i)=length(all_coe_fi);
        else
            index_coe_fi(i)=where(1);
        end
    end
    for i=1:length(coe_fi)
        New_String{i,1}=strcat(New_String{i,1},':',char(string(index_coe_fi(i))));
    end
    for i=1:length(coe_fi)
        if strcmp(New_String{i,3},'Boson')
            row_end=size(Str_single,1);
            for loop=1:Nsites
                if loop==New_String{i,2}
                    Str_single{row_end+1,loop}=New_String{i,1};
                else
                    Str_single{row_end+1,loop}='I:1';
                end
            end
        else
            row_end=size(Str_single,1);
            for loop=1:Nsites
                if loop==New_String{i,2}
                    Str_single{row_end+1,loop}=New_String{i,1};
                elseif loop<New_String{i,2}
                    Str_single{row_end+1,loop}='F:1';
                elseif loop>New_String{i,2}
                    Str_single{row_end+1,loop}='I:1';
                end
            end
        end
    end
end
%Main program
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
error=0;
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
    Number=0;
    for i=1:length(right_index)
        Number=Number+length(right_index{i});
    end
    error=error+abs(Number-size(Mid_A_next,2));
end
if error>0
    'warnning'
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

function [Str_single] = Add_Term_Fermion(Str_single,Nsites,index_l,index_r,first_str,second_str)
row_end=size(Str_single,1);
for loop=1:Nsites
    if loop==min(index_l,index_r)
        Str_single{row_end+1,loop}=first_str;
    elseif loop==max(index_l,index_r)
        Str_single{row_end+1,loop}=second_str;
    elseif loop<min(index_l,index_r) || loop>max(index_l,index_r)
        Str_single{row_end+1,loop}='I:1';
    else
        Str_single{row_end+1,loop}='F:1';
    end
end
function [Str_single] = Add_Term_Boson(Str_single,Nsites,index_l,index_r,first_str,second_str)
row_end=size(Str_single,1);
for loop=1:Nsites
    if loop==index_l
        Str_single{row_end+1,loop}=first_str;
    elseif loop==index_r
        Str_single{row_end+1,loop}=second_str;
    else
        Str_single{row_end+1,loop}='I:1';
    end
end