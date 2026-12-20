function make_fig5()
% KV260 scores and aggregate spike totals are measured. Times use the integer replay.
folder=fileparts(mfilename('fullpath')); stem='fig5';
[f,a,s,t]=openPage(folder,stem); cleaner=onCleanup(@()close(f));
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
titleAt(a,s,3,10,'a','Final layer spike times');
seg(a,[132 132],[6 14],s.blue,1.5); txt(a,138,10,'Reset',9.5,s.ink,'left');
seg(a,[172 172],[6 14],s.red,1.5); txt(a,178,10,'Selected start',9.5,s.ink,'left');
seg(a,[243 243],[6 14],s.grey,1.5); txt(a,249,10,'Both',9.5,s.ink,'left');
txt(a,326,10,'Count',9.5,s.ink);
xx=@(x) 38+(x-1)*2.65;
for k=[1 20 40 60 80 100]
    seg(a,[xx(k) xx(k)],[21 127],s.faint,.45);
    txt(a,xx(k),136,num2str(k),9,s.ink);
end
text(a,8,74,'Neuron','Rotation',90,'FontName','Times New Roman','FontSize',10,'HorizontalAlignment','center','Color',s.ink);
for j=1:10
    y=26+10.5*(j-1);
    txt(a,28,y,num2str(j),9,s.ink,'right');
    txt(a,326,y,num2str(sum(A(:,j))),9,s.ink);
    seg(a,[xx(1)-2 xx(100)+2],[y y],s.faint,.45);
    shared=A(:,j)&B(:,j);
    ticks(a,xx(find(shared)),y,3.3,s.grey,1.0);
    ticks(a,xx(find(A(:,j)&~shared)),y-1.9,1.7,s.blue,1.5);
    ticks(a,xx(find(B(:,j)&~shared)),y+1.9,1.7,s.red,1.5);
end
seg(a,[xx(1)-2 xx(100)+2],[127 127],s.grey,.65);
txt(a,169,148,'Time step',10,s.ink);
seg(a,[348 348],[4 148],s.line,.55);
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
seg(a,[357 493],[99 99],s.line,.6);
txt(a,425,113,[grouped(t.layer_two_events(2)) ' spikes in each run'],10.5,s.ink);
txt(a,425,130,[grouped(t.displaced_events(2)) ' spikes shifted'],10.5,s.ink);
txt(a,425,144,'(16.80%)',10.5,s.ink);
seg(a,[3 496],[159 159],s.line,.6);
seg(a,[248 248],[166 251],s.line,.6);
titleAt(a,s,3,171,'b','Reversals with selected starts (2,264 records)');
titleAt(a,s,259,171,'c','Changes after carry (11,040 presentations)');
% Each fixed-count reversal also belongs to the unrestricted set.
x0=68; scale=13;
for v=0:3:9
    x=x0+scale*v;
    seg(a,[x x],[185 231],s.faint,.55);txt(a,x,242,[num2str(v) '%'],9,s.ink);
end
names={'Any count','Fixed count'};
for k=1:2
    y=195+24*(k-1);
    txt(a,3,y,names{k},10,s.ink,'left');
    fillRect(a,x0,y-6,pct(k)*scale,12,s.blue);
    txt(a,x0+5,y,num2str(t.changed(k)),9.5,s.white,'left','bold');
    txt(a,238,y,sprintf('%.2f%%',pct(k)),10.5,s.ink,'right','bold');
end
seg(a,[x0 x0],[185 231],s.grey,.6);seg(a,[x0 x0+scale*9],[231 231],s.grey,.6);
x0=311; scale=183;
for v=0:.2:.6
    x=x0+scale*v;
    seg(a,[x x],[183 232],s.faint,.55);txt(a,x,242,[num2str(v) '%'],9,s.ink);
end
names={'First','Last','Both'};
for j=1:3
    y=190+16*(j-1);
    txt(a,259,y,names{j},10,s.ink,'left');
    seg(a,[x0 x0+pct(j+2)*scale],[y y],s.ink,1.15);
    line(a,x0+pct(j+2)*scale,y,'Marker','o','MarkerSize',5.8,'MarkerFaceColor',s.ink,'MarkerEdgeColor','w','LineWidth',.55);
    txt(a,495,y,sprintf('%.3f%%',pct(j+2)),10.5,s.ink,'right','bold');
end
seg(a,[x0 x0],[183 232],s.grey,.6);seg(a,[x0 x0+scale*.7],[232 232],s.grey,.6);
publishPage(f,folder,stem);
end

function ticks(a,x,y,h,c,w)
if isempty(x),return;end
x=x(:)';m=nan(1,length(x));
X=[x;x;m]; Y=[(y-h)*ones(size(x));(y+h)*ones(size(x));m];
seg(a,X(:),Y(:),c,w);
end

function [f,a,s,t]=openPage(folder,stem)
% All geometry is in typographic points. The axes fill a 176 by 90 mm page.
t=readtable(fullfile(folder,[stem '.csv']),'TextType','string');
% Okabe-Ito palette: black #000000, bluish green #009E73, vermilion #D55E00, blue #0072B2.
s.ink=[0 0 0]; s.teal=[0 158 115]/255; s.red=[213 94 0]/255;
s.blue=[0 114 178]/255; s.grey=[.45 .45 .45];
s.muted=s.ink; s.line=[.8 .8 .8]; s.faint=[.9 .9 .9];
s.white=[1 1 1]; s.w=17.6*72/2.54; s.h=9.0*72/2.54;
f=figure('Visible','off','Color','white','Name',stem,'NumberTitle','off', ...
    'Units','centimeters','Position',[2 2 17.6 9.0],'PaperUnits','centimeters', ...
    'PaperPositionMode','manual','PaperSize',[17.6 9.0],'PaperPosition',[0 0 17.6 9.0]);
a=axes(f,'FontName','Times New Roman','Units','normalized','Position',[0 0 1 1], ...
    'XLim',[0 s.w],'YLim',[0 s.h],'YDir','reverse','Visible','off','NextPlot','add','Color','none');
end
function titleAt(a,s,x,y,letter,description)
txt(a,x,y,letter,12.5,s.ink,'left','bold');
txt(a,x+14,y,description,10.5,s.ink,'left');
end
function txt(a,x,y,str,pt,c,align,weight)
if nargin<7, align='center'; end
if nargin<8, weight='normal'; end
text(a,x,y,char(str),'FontName','Times New Roman','FontUnits','points','FontSize',pt, ...
    'Color',c,'HorizontalAlignment',align,'VerticalAlignment','middle','FontWeight',weight, ...
    'Interpreter','none','Clipping','off');
end
function seg(a,x,y,c,w)
line(a,x,y,'Color',c,'LineWidth',w);
end
function fillRect(a,x,y,w,h,c)
patch(a,x+[0 w w 0],y+[0 0 h h],c,'EdgeColor','none');
end
function out=signed(v,places)
fmt=['%+.' num2str(places) 'f'];
out=strrep(sprintf(fmt,v),'-',char(8722));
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
assert(all(abs([d.Width d.Height]-[17.6 9.0]*600/2.54)<4));
fprintf('%s complete, %d x %d pixels\n',stem,d.Width,d.Height);
end

