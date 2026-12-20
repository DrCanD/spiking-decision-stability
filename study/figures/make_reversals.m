function make_reversals()
% Composite Fig. 3. Run make_reversals alongside the three source CSV files.
% Coordinates use PostScript points. The 176 mm page preserves both original
% panel scales. Spike times come from integer replay, totals from the KV260.
folder=fileparts(mfilename('fullpath'));
[f,ax,s]=canvas();
cleanup=onCleanup(@()close(f));
plotImages(ax,s,folder);
rule(ax,[3 496],[s.shift-7 s.shift-7],s.line,.6);
% A second origin keeps all coordinates of the spike raster in native points.
digits=axes(f,'Visible','off','NextPlot','add','Units','normalized',...
    'Position',[0 0 1 (s.h-s.shift)/s.h],'XLim',[0 s.w],...
    'YLim',[0 s.h-s.shift],'YDir','reverse','Color','none',...
    'FontName','Times New Roman','FontSize',10);
plotDigits(digits,s,folder);
publishPage(f,folder,'reversals');
end

function plotImages(ax,s,folder)
% CIFAR, D33, PC TF32, final hidden LIF layer. Counts are distinct targets.
a=readtable(fullfile(folder,'fig3.csv'),'TextType','string');
assert(isequal(a.policy,["Raw";"Halved";"Clipped";"Fractional"]));
assert(all(a.targets==5000 & a.predecessors==5000 & a.draws==3));
assert(all(a.missed_targets==a.all_targets-a.sample_targets));
q=find(a.policy=="Clipped");
assert(a.unit_interval_targets(q)>=a.all_targets(q));
rates=100*[a.sample_targets a.all_targets]./a.targets;
levels=[rates(q,:) 100*a.unit_interval_targets(q)/a.targets(q)];
missed=100*a.missed_targets(q)/a.all_targets(q);
% Distinct previous images in the complete pool, three randomized assignments.
titleAt(ax,s,4,10,'a','Predecessors in the image classifier');
titleAt(ax,s,275,10,'b','Clipped voltages');
fillRect(ax,20,24,10,7,s.blue);
txt(ax,35,27.5,'Three random draws',10,s.ink,'left');
fillRect(ax,139,24,10,7,s.red);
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
        fillRect(ax,x(0),cy-4.2,right-x(0),8.4,color(k,:));
        v=txt(ax,right+4,cy,sprintf('%.2f',rates(j,k)),9.75,s.ink,'left');
        set(v,'BackgroundColor','w','Margin',.7);
    end
end
rule(ax,[x(0) x(60)],[bottom bottom],s.grey,.7);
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
    fillRect(ax,barX(k)-17,top,34,bottom-top,color(k,:));
    txt(ax,barX(k),top-8.5,sprintf('%.2f%%',levels(k)),10.25,s.ink);
    txt(ax,barX(k),190,label1{k},10,s.ink);
    txt(ax,barX(k),202,label2{k},10,s.ink);
end
rule(ax,[306 490],[bottom bottom],s.grey,.7);
t=txt(ax,279,110,'Targets with a decision change (%)',10.1,s.ink);
t.Rotation=90;
end

function plotDigits(a,s,folder)
t=readtable(fullfile(folder,'fig5.csv'),'TextType','string');
assert(isequal(t.condition,["free_count";"fixed_count";"first";"last";"both"]));
assert(isequal(t.changed,[194;118;63;25;71]));
assert(isequal(t.presentations,[2264;2264;11040;11040;11040]));
pct=100*t.changed./t.presentations;
margin=[t.five_margin_center(2),t.five_margin_shifted(2)];
assert(isequal(margin,[133387,-206213]));
assert(round(100*t.displaced_events(2)/t.layer_two_events(2),2)==16.8);
assert(isequal(t.predicted(1:2),t.changed(1:2)));
r=readmatrix(fullfile(folder,'fig5_raster.csv'));
assert(isequal(size(r),[100 21]) && isequal(r(:,1),(1:100)'));
A=r(:,2:11); B=r(:,12:21);
assert(all(A(:)==0|A(:)==1) && all(B(:)==0|B(:)==1) && isequal(sum(A),sum(B)));
titleAt(a,s,3,10,'c','Spike times for a spoken digit');
rule(a,[163 163],[6 14],s.blue,1.5); txt(a,169,10,'Reset',9.5,s.ink,'left');
rule(a,[203 203],[6 14],s.red,1.5); txt(a,209,10,'Selected start',9.5,s.ink,'left');
rule(a,[274 274],[6 14],s.grey,1.5); txt(a,280,10,'Both',9.5,s.ink,'left');
txt(a,326,10,'Count',9.5,s.ink);
xx=@(x) 38+(x-1)*2.65;
for k=[1 20 40 60 80 100]
    rule(a,[xx(k) xx(k)],[21 127],s.faint,.45);
    txt(a,xx(k),136,num2str(k),9,s.ink);
end
tlabel=txt(a,8,74,'Neuron',10,s.ink); tlabel.Rotation=90;
for j=1:10
    y=26+10.5*(j-1);
    txt(a,28,y,num2str(j),9,s.ink,'right');
    txt(a,326,y,num2str(sum(A(:,j))),9,s.ink);
    rule(a,[xx(1)-2 xx(100)+2],[y y],s.faint,.45);
    shared=A(:,j)&B(:,j);
    ticks(a,xx(find(shared)),y,3.3,s.grey,1.0);
    ticks(a,xx(find(A(:,j)&~shared)),y-1.9,1.7,s.blue,1.5);
    ticks(a,xx(find(B(:,j)&~shared)),y+1.9,1.7,s.red,1.5);
end
rule(a,[xx(1)-2 xx(100)+2],[127 127],s.grey,.65);
txt(a,169,148,'Time step',10,s.ink);
rule(a,[348 348],[4 148],s.line,.55);
txt(a,423,10,'Score for five minus score for acht',9.3,s.ink);
names={'Reset','Selected start'};
words={'five','acht'};
cols=[s.blue;s.red];
for j=1:2
    y=31+39*(j-1);
    txt(a,358,y,names{j},10,s.ink,'left');
    txt(a,491,y,words{j},12,cols(j,:),'right','bold');
    signchar='+'; if margin(j)<0, signchar=char(8722); end
    txt(a,491,y+15,[signchar grouped(margin(j))],11,s.ink,'right');
end
rule(a,[357 493],[99 99],s.line,.6);
txt(a,425,113,[grouped(t.layer_two_events(2)) ' spikes in each run'],10.5,s.ink);
txt(a,425,130,[grouped(t.displaced_events(2)) ' spikes shifted'],10.5,s.ink);
txt(a,425,144,sprintf('(%.2f%%)',100*t.displaced_events(2)/t.layer_two_events(2)),10.5,s.ink);
rule(a,[3 496],[159 159],s.line,.6);
rule(a,[248 248],[166 251],s.line,.6);
titleAt(a,s,3,171,'d','Reversals with selected starts (2,264 recordings)');
titleAt(a,s,259,171,'e','Changes after carry (11,040 presentations)');
% Each fixed-count reversal also belongs to the unrestricted set.
x0=68; scale=13;
for v=0:3:9
    x=x0+scale*v;
    rule(a,[x x],[185 231],s.faint,.55);txt(a,x,242,[num2str(v) '%'],9,s.ink);
end
names={'Any count','Fixed count'};
for k=1:2
    y=195+24*(k-1);
    txt(a,3,y,names{k},10,s.ink,'left');
    fillRect(a,x0,y-6,pct(k)*scale,12,s.blue);
    txt(a,x0+5,y,num2str(t.changed(k)),9.5,s.white,'left','bold');
    txt(a,238,y,sprintf('%.2f%%',pct(k)),10.5,s.ink,'right','bold');
end
rule(a,[x0 x0],[185 231],s.grey,.6);rule(a,[x0 x0+scale*9],[231 231],s.grey,.6);
x0=311; scale=183;
for v=0:.2:.6
    x=x0+scale*v;
    rule(a,[x x],[183 232],s.faint,.55);txt(a,x,242,[num2str(v) '%'],9,s.ink);
end
names={'First','Last','Both'};
for j=1:3
    y=190+16*(j-1);
    txt(a,259,y,names{j},10,s.ink,'left');
    rule(a,[x0 x0+pct(j+2)*scale],[y y],s.ink,1.15);
    line(a,x0+pct(j+2)*scale,y,'Marker','o','MarkerSize',5.8,'MarkerFaceColor',s.ink,'MarkerEdgeColor','w','LineWidth',.55);
    txt(a,495,y,sprintf('%.3f%%',pct(j+2)),10.5,s.ink,'right','bold');
end
rule(a,[x0 x0],[183 232],s.grey,.6);rule(a,[x0 x0+scale*.7],[232 232],s.grey,.6);
end

function [f,ax,s]=canvas()
% Coordinates and fonts are in PostScript points.
s.w=17.6*72/2.54; s.shift=8.0*72/2.54; s.h=17.0*72/2.54;
s.white=[1 1 1]; s.line=[.8 .8 .8]; s.faint=[.9 .9 .9];
% Okabe Ito palette with neutral gray axes and grid lines.
s.ink=[0 0 0]; s.teal=[0 158 115]/255; s.red=[213 94 0]/255;
s.blue=[0 114 178]/255; s.grey=[0.45 0.45 0.45]; s.grid=[0.88 0.88 0.88];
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
function ticks(a,x,y,h,c,w)
if isempty(x),return;end
x=x(:)';m=nan(1,length(x));
X=[x;x;m]; Y=[(y-h)*ones(size(x));(y+h)*ones(size(x));m];
rule(a,X(:),Y(:),c,w);
end

function titleAt(a,s,x,y,letter,description)
txt(a,x,y,letter,12.5,s.ink,'left','bold');
txt(a,x+14,y,description,11,s.ink,'left');
end
function fillRect(a,x,y,w,h,c)
patch(a,x+[0 w w 0],y+[0 0 h h],c,'EdgeColor','none');
end
function out=grouped(n)
out=sprintf('%d',abs(n));
for idx=length(out)-2:-3:2
    out=[out(1:idx-1) ',' out(idx:end)];
end
end
function publishPage(f,folder,stem)
drawnow;
name=fullfile(folder,stem);
savefig(f,[name '.fig']);
print(f,[name '.pdf'],'-dpdf','-vector');
print(f,[name '.png'],'-dpng','-r600');
d=imfinfo([name '.png']);
assert(all(abs([d.Width d.Height]-[17.6 17.0]*600/2.54)<4));
fprintf('%s complete, %d x %d pixels\n',stem,d.Width,d.Height);
end

