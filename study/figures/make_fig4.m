function make_fig4()
% D49 triggered HAPT windows. Figure 4 is fully specified by fig4.csv.
% Input table from plotdata.py. "early" and "late" refer to reset priority.
% Rates use 5,920 presentations. Count error uses 6,080 first-layer tuples.
folder=fileparts(mfilename('fullpath')); name=fullfile(folder,'fig4');
d=readtable([name '.csv'],'TextType','string');
isCount=d.metric=="mean_abs_events";
assert(height(d)==23 && sum(isCount)==2);
assert(all(d.denominator==5920+160*isCount));
assert(all(abs((100-99*isCount).*d.numerator./d.denominator-d.estimate)<1e-9));
assert(all(d.lower95<=d.estimate & d.estimate<=d.upper95));
assert(all(d.metric(1:17)=="changed_pct") && all(d.metric(20:23)=="certified_pct"));
assert(isequal(d.numerator([1 7 8 11 17 20 22 23]),[959;204;952;204;0;2748;4401;5920]));
% Okabe-Ito palette. Shapes distinguish policies without colour.
ink=[0 0 0]; blue=[0 114 178]/255; orange=[213 94 0]/255;
green=[0 158 115]/255; purple=[204 121 167]/255;
lite=.90*ones(1,3); rule=.77*ones(1,3); axisInk=.45*ones(1,3);
cm=[17.6 9.2]; pt=cm*72/2.54;
f=figure('Visible','off','Color','white','Name','fig4','NumberTitle','off',...
    'Units','centimeters','Position',[2 2 cm],'PaperUnits','centimeters',...
    'PaperPositionMode','manual','PaperSize',cm,'PaperPosition',[0 0 cm]);
cleanup=onCleanup(@()close(f));
a=axes(f,'FontName','Times New Roman','Units','normalized','Position',[0 0 1 1],...
    'XLim',[0 pt(1)],'YLim',[0 pt(2)],'YDir','reverse','Visible','off','NextPlot','add','Color','none');
titleAt(3,10,'a','Decisions changed from full reset');
txt(494,10,sprintf('No reset   %.2f%%         Full reset   %.2f%%',d.estimate(1),d.estimate(17)),10,ink,'right');
keys=["early" "late" "uniform" "random" "sensitivity"];
labels={'First layer first','Last layer first','Equal split','Random','Sensitivity'};
col=[blue;orange;purple;ink;green];
symbols={'s','^','v','d','o'};
txt(3,29,'Reset order',10,ink,'left','bold');
for j=1:3
    k=16*j; L=76+(j-1)*142; R=L+90;
    tx=@(q)L+q*(R-L)/20;
    txt(L+61,29,sprintf('%d resets (%d%%)',k,25*j),10,ink,'center','bold');
    gridScale(tx,0:5:20,39,121,132,'%.0f%%');
    for i=1:5
        y=47+(i-1)*16.5;
        if j==1, txt(3,y,labels{i},10,ink,'left'); end
        row=find(d.metric=="changed_pct" & d.reset_count==k & d.policy==keys(i));
        assert(isscalar(row) && d.upper95(row)<=20);
        c=col(i,:);
        seg([L tx(d.estimate(row))],[y y],c,.72);
        interval(row,tx,y,c,symbols{i});
        txt(L+134,y,sprintf('%.2f%%',d.estimate(row)),10,ink,'right','bold');
    end
end
seg([3 496],[143 143],rule,.65);
seg([243 243],[149 257],rule,.6);
titleAt(3,155,'b','16 sensitivity resets versus 48 random resets');
titleAt(252,155,'c','Certified decisions with the first layer reset');
txt(104,176,'Decisions changed',9.5,ink);
txt(196,176,'Count error (events)',9.5,ink);
X=@(q)68+q*4.1; Y=@(q)160+q*28;
gridScale(X,[0 6 12],188,240,251,'%.0f%%');
gridScale(Y,[0 .75 1.5],188,240,251,'%g');
for j=1:2
    k=16+32*(j-1); i=6-j;
    y=200+(j-1)*27;
    txt(3,y,sprintf('%s, %d',labels{i},k),9.5,ink,'left');
    r=find(d.metric=="changed_pct" & d.policy==keys(i) & d.reset_count==k);
    e=find(isCount & d.policy==keys(i) & d.reset_count==k);
    assert(isscalar(r) && isscalar(e) && d.upper95(r)<12 && d.upper95(e)<1.5);
    seg([X(0) X(d.estimate(r))],[y y],col(i,:),.75);
    seg([Y(0) Y(d.estimate(e))],[y y],col(i,:),.75);
    interval(r,X,y,col(i,:),symbols{i});
    interval(e,Y,y,col(i,:),symbols{i});
    txt(150,y,sprintf('%.2f%%',d.estimate(r)),10,ink,'right','bold');
    txt(235,y,sprintf('%.3f',d.estimate(e)),10,ink,'right','bold');
end
txt(252,176,'Counters reset',9.5,ink,'left');
txt(412,176,'Certified share',9.5,ink);
rows=find(d.metric=="certified_pct");
assert(isequal(d.reset_count(rows),[32;48;48;64]));
assert(isequal(d.policy(rows),["shared";"early";"sensitivity";"shared"]));
names={'32, first layer','48, first layer first','48, sensitivity','64, both layers'};
C=[ink;blue;green;ink]; symbol={'o','s','o','o'};
U=@(q)337+q*1.10;
gridScale(U,[0 25 50 75 100],184,240,251,'%.0f%%');
for j=1:4
    row=rows(j);
    y=190+14.5*(j-1);
    txt(252,y,names{j},9.5,ink,'left');
    seg([U(0) U(d.estimate(row))],[y y],C(j,:),.72);
    interval(row,U,y,C(j,:),symbol{j});
    txt(495,y,sprintf('%.2f%%',d.estimate(row)),10,ink,'right','bold');
end
drawnow;
savefig(f,[name '.fig']);
print(f,[name '.pdf'],'-dpdf','-vector');
print(f,[name '.png'],'-dpng','-r600');
img=imfinfo([name '.png']);
assert(all(abs([img.Width img.Height]-cm*600/2.54)<4));
fprintf('fig4 complete, %d x %d pixels\n',img.Width,img.Height);

function gridScale(map,ticks,top,bottom,labelY,fmt)
    for tick=ticks
        pos=map(tick);
        seg([pos pos],[top bottom],lite,.55);
        txt(pos,labelY,sprintf(fmt,tick),9,ink);
    end
    seg([map(ticks(1)) map(ticks(end))],[bottom bottom],axisInk,.6);
    seg([map(ticks(1)) map(ticks(1))],[top bottom],axisInk,.6);
end
function interval(idx,map,yy,c,mark)
    lo=map(d.lower95(idx)); hi=map(d.upper95(idx));
    if hi>lo
        seg([lo hi],[yy yy],c,1.35);
        seg([lo lo],yy+[-3.4 3.4],c,.85);
        seg([hi hi],yy+[-3.4 3.4],c,.85);
    end
    line(a,map(d.estimate(idx)),yy,'Marker',mark,'MarkerSize',5.1,...
        'MarkerFaceColor',c,'MarkerEdgeColor','white','LineWidth',.45);
end
function titleAt(x,y,letter,desc)
    txt(x,y,letter,12.5,ink,'left','bold');
    txt(x+14,y,desc,10.5,ink,'left');
end
function txt(x,y,str,sz,c,align,weight)
    if nargin<6, align='center'; end
    if nargin<7, weight='normal'; end
    text(a,x,y,char(str),'FontName','Times New Roman','FontUnits','points','FontSize',sz,...
        'Color',c,'HorizontalAlignment',align,'VerticalAlignment','middle','FontWeight',weight,...
        'Interpreter','none','Clipping','off');
end
function seg(x,y,c,w)
    line(a,x,y,'Color',c,'LineWidth',w);
end
end
