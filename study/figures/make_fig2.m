function make_fig2()
% Eight-step illustration, extending the centered pathway of neuron.csv.
% Each of the four starts represents an interval of width 1/4 on [0,1).
folder=fileparts(mfilename('fullpath')); stem='fig2';
[f,a,s,t]=openPage(folder,stem); cleaner=onCleanup(@()close(f));
assert(isequal(t.step,(1:8)') && all(t.probability==.25) && all(t.leak==.5));
start=[.75;.50;.25;0]; step=t.step';
q=floor(start+cumsum(t.probability'));
z=diff([zeros(4,1) q],1,2);
assert(all(sum(z,2)==2) && isequal(z(2,:)',t.centered_spike));
state=zeros(4,9);
for k=1:8
    state(:,k+1)=t.leak(k)*state(:,k)+z(:,k);
end
assert(isequal(state(2,2:end)',t.centered_state));
v=state(:,9); assert(isequal(v,[17;34;68;136]/128));
M=v-v';
assert(min(M(:))==min(v)-max(v) && M(1,end)==-119/128);
titleAt(a,s,3,11,'a','Two spikes in eight steps');
titleAt(a,s,195,11,'b','Final state');
titleAt(a,s,315,11,'c','Difference between receivers');
seg(a,[186 186],[3 180],s.line,.55);
seg(a,[306 306],[3 180],s.line,.55);
stepX=46+step*15.5-15.5;
rowY=65+31*(0:3);
txt(a,17,44,'Start',9.5,s.muted);
txt(a,mean(stepX),30,'Time step',9.5,s.muted);
for j=1:8
    txt(a,stepX(j),44,num2str(j),9.5,s.muted);
    seg(a,[stepX(j) stepX(j)],[52 172],s.faint,.5);
end
txt(a,172,44,'Total',9.5,s.muted);
cols=[s.teal;s.blue;s.blue;s.red];
for i=1:4
    y=rowY(i); c=cols(i,:);
    txt(a,17,y,sprintf('%.2f',start(i)),10,s.ink);
    seg(a,stepX([1 end]),[y+6 y+6],s.line,.65);
    for j=find(z(i,:))
        x=stepX(j);
        seg(a,[x x],[y+6 y-7],c,1.6);
        line(a,x,y-7,'Marker','o','MarkerSize',4.6,'MarkerFaceColor',c,'MarkerEdgeColor',c);
    end
    txt(a,172,y,num2str(sum(z(i,:))),10,s.ink);
end
% A common zero on the bar plot makes the ratio of final states visible.
x0=197; scale=64;
for tick=[0 .5 1]
    x=x0+scale*tick;
    seg(a,[x x],[52 172],s.faint,.55);
    txt(a,x,44,sprintf('%g',tick),9.5,s.muted);
end
for i=1:4
    y=rowY(i);c=cols(i,:);
    fillRect(a,x0,y-5.5,scale*v(i),11,c);
    txt(a,298,y,sprintf('%.3f',round(v(i),3)),10,s.ink,'right','bold');
end
seg(a,[x0 x0],[52 172],s.grey,.65);
% Rows and columns refer to independently chosen counter values.
x0=349; w=36.4;
txt(a,x0+2*w,30,'Start for B',9.5,s.muted);
txt(a,330,30,'Start',9.5,s.muted);
txt(a,330,44,'for A',9.5,s.muted);
for j=1:4
    txt(a,x0+(j-.5)*w,44,sprintf('%.2f',start(j)),9.5,s.muted);
end
for i=1:4
    y=rowY(i);
    txt(a,330,y,sprintf('%.2f',start(i)),9.5,s.muted);
    for j=1:4
        val=M(i,j);x=x0+(j-1)*w;
        c=s.teal; if val<0, c=s.red; end
        alpha=.075+.175*abs(val)/max(abs(M(:)));
        bg=(1-alpha)*s.white+alpha*c; fg=s.ink; weight='normal';
        if val==0, bg=[.9 .9 .9]; end
        if i==1 && j==4, bg=s.red; fg=s.ink; weight='bold'; end
        fillRect(a,x,y-13.6,w-1.0,27.2,bg);
        valstr=signed(val,3);
        if val==0, valstr='0'; end
        txt(a,x+.5*w,y,valstr,9.5,fg,'center',weight);
    end
end
seg(a,[3 496],[182 182],s.line,.6);
txt(a,3,200,'Input per step',10,s.ink,'left');
txt(a,66,200,sprintf('%.2f',t.probability(1)),10,s.blue,'left','bold');
txt(a,120,200,'State retained per step',10,s.ink,'left');
txt(a,215,200,sprintf('%.0f%%',100*t.leak(1)),10,s.blue,'left','bold');
txt(a,315,200,['Minimum of A ' char(8722) ' B'],10,s.ink,'left');
txt(a,492,200,signed(min(M(:)),3),11,s.ink,'right','bold');
publishPage(f,folder,stem);
end

function [f,a,s,t]=openPage(folder,stem)
% All geometry is in typographic points. The axes fill a 176 by 77 mm page.
t=readtable(fullfile(folder,[stem '.csv']),'TextType','string');
% Okabe-Ito palette: black #000000, bluish green #009E73, vermilion #D55E00, blue #0072B2.
s.ink=[0 0 0]; s.teal=[0 158 115]/255; s.red=[213 94 0]/255;
s.blue=[0 114 178]/255; s.grey=[.45 .45 .45];
s.muted=s.ink; s.line=[.8 .8 .8]; s.faint=[.9 .9 .9];
s.white=[1 1 1]; s.w=17.6*72/2.54; s.h=7.7*72/2.54;
f=figure('Visible','off','Color','white','Name',stem,'NumberTitle','off', ...
    'Units','centimeters','Position',[2 2 17.6 7.7],'PaperUnits','centimeters', ...
    'PaperPositionMode','manual','PaperSize',[17.6 7.7],'PaperPosition',[0 0 17.6 7.7]);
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
assert(all(abs([d.Width d.Height]-[17.6 7.7]*600/2.54)<4));
fprintf('%s complete, %d x %d pixels\n',stem,d.Width,d.Height);
end
