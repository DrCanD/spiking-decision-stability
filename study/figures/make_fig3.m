function make_fig3()
% D33, PC TF32, last hidden LIF layer. Counts are distinct targets.
% Run make_fig3 from a folder containing this function and fig3.csv.
folder=fileparts(mfilename('fullpath'));
a=readtable(fullfile(folder,'fig3.csv'),'TextType','string');
assert(isequal(a.policy,["Raw";"Halved";"Clipped";"Fractional"]));
assert(all(a.targets==5000 & a.predecessors==5000 & a.draws==3));
assert(all(a.missed_targets==a.all_targets-a.sample_targets));
q=find(a.policy=="Clipped");
assert(a.unit_interval_targets(q)>=a.all_targets(q));
rates=100*[a.sample_targets a.all_targets]./a.targets;
levels=[rates(q,:) 100*a.unit_interval_targets(q)/a.targets(q)];
missed=100*a.missed_targets(q)/a.all_targets(q);
[f,ax,s]=canvas();
cleanup=onCleanup(@()close(f));
% Distinct previous images in the complete pool, three randomized assignments.
txt(ax,4,10,'a',12.5,s.ink,'left','bold');
txt(ax,20,10,'Initial voltage',11,s.ink,'left');
txt(ax,275,10,'b',12.5,s.ink,'left','bold');
txt(ax,291,10,'Clipped voltages',11,s.ink,'left');
rect(ax,20,24,10,7,s.blue);
txt(ax,35,27.5,'Three random draws',10,s.ink,'left');
rect(ax,139,24,10,7,s.red);
txt(ax,154,27.5,'All 5,000 predecessors',10,s.ink,'left');
txt(ax,291,27.5,sprintf('Three draws missed %d of %d targets (%.2f%%)',a.missed_targets(q),a.all_targets(q),missed),10,s.ink,'left');
x=@(v) 58+194*v/60;
bottom=178;
for t=0:15:60
    rule(ax,[x(t) x(t)],[40 bottom],s.grid,.55);
    txt(ax,x(t),189,string(t),9.5,s.ink);
end
y=[56 91 126 161];
for j=1:4
    txt(ax,51,y(j),a.policy(j),10.25,s.ink,'right');
    color=[s.blue;s.red];
    for k=1:2
        cy=y(j)+12.5*(k-1.5);
        right=x(rates(j,k));
        rect(ax,x(0),cy-4.2,right-x(0),8.4,color(k,:));
        v=txt(ax,right+4,cy,sprintf('%.2f',rates(j,k)),9.75,s.ink,'left');
        set(v,'BackgroundColor','w','Margin',.7);
    end
end
rule(ax,[x(0) x(60)],[bottom bottom],s.gray,.7);
txt(ax,154,207,'Targets with a decision change (%)',10.5,s.ink);
% The complete set of unit-interval starts includes all clipped predecessors.
barX=[335 398 461]; Y=@(v)bottom-27*v;
for t=0:5
    rule(ax,[306 490],[Y(t) Y(t)],s.grid,.55);
    txt(ax,299,Y(t),string(t),9.5,s.ink,'right');
end
color=[s.blue;s.red;s.teal];
label1={'Three','All 5,000','Independent'};
label2={'draws','predecessors','voltages'};
for k=1:3
    top=Y(levels(k));
    rect(ax,barX(k)-17,top,34,bottom-top,color(k,:));
    txt(ax,barX(k),top-8.5,sprintf('%.2f%%',levels(k)),10.25,s.ink);
    txt(ax,barX(k),190,label1{k},10,s.ink);
    txt(ax,barX(k),202,label2{k},10,s.ink);
end
rule(ax,[306 490],[bottom bottom],s.gray,.7);
t=txt(ax,279,110,'Targets with a decision change (%)',10.1,s.ink);
t.Rotation=90;
saveplot(f,folder,'fig3');
end
function rect(ax,x,y,w,h,c)
patch(ax,x+[0 w w 0],y+[0 0 h h],c,'EdgeColor','none');
end

function [f,ax,s]=canvas()
% Coordinates and fonts are in PostScript points.
s.w=17.6*72/2.54; s.h=7.7*72/2.54;
% Okabe Ito palette with neutral gray axes and grid lines.
s.ink=[0 0 0]; s.teal=[0 158 115]/255; s.red=[213 94 0]/255;
s.blue=[0 114 178]/255; s.gray=[0.45 0.45 0.45]; s.grid=[0.88 0.88 0.88];
f=figure('Visible','off','Color','w','NumberTitle','off','Units','inches',...
    'Position',[1 1 s.w/72 s.h/72],'PaperUnits','inches','PaperSize',[s.w s.h]/72,...
    'PaperPositionMode','manual','PaperPosition',[0 0 s.w s.h]/72);
ax=axes(f,'Visible','off','NextPlot','add','Units','normalized','Position',[0 0 1 1],...
    'XLim',[0 s.w],'YLim',[0 s.h],'YDir','reverse','Color','none',...
    'FontName','Times New Roman','FontSize',10);
end
function h=txt(ax,x,y,t,sz,rgb,align,weight)
if nargin<7, align='center'; end
if nargin<8, weight='normal'; end
h=text(ax,x,y,char(t),'FontName','Times New Roman','FontUnits','points','FontSize',sz,...
    'FontWeight',weight,'FontAngle','normal','Color',rgb,'Interpreter','none',...
    'Clipping','off','VerticalAlignment','middle','HorizontalAlignment',align);
end
function rule(ax,x,y,c,w,ls)
if nargin<6, ls='-'; end
line(ax,x,y,'Color',c,'LineWidth',w,'LineStyle',ls);
end
function saveplot(f,folder,name)
drawnow;
p=fullfile(folder,name);
savefig(f,[p '.fig']);
print(f,[p '.pdf'],'-dpdf','-vector');
print(f,[p '.png'],'-dpng','-r600');
end
