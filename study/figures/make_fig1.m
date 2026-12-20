function make_fig1()
% SSC. Shuffled presentation orders, three networks, all 498 speakers.
% Source table: pooled.csv, last_mixed and all_mixed rows, scope all.
folder=fileparts(mfilename('fullpath')); stem='fig1';
[f,a,s,t]=openPage(folder,stem); cleaner=onCleanup(@()close(f));
assert(isequal(t.mode,["last_mixed";"all_mixed"]) && all(t.n==183438));
changes=[t.center_loss t.center_gain t.center_wrong_other];
assert(all(sum(changes,2)==t.vs_center));
assert(all(t.correct-t.correct_center==t.center_gain-t.center_loss));
frac=100*t.vs_center./t.n;
split=100*changes(2,:)/t.n(2);
ac=100*[t.correct_center(2) t.correct(2)]/t.n(2);
delta=diff(ac);
assert(round(delta,3)==-.007 && round(frac(2),2)==5.87);
% The first changed target in the first order and the same target in the next order.
e=readtable(fullfile(folder,'fig1_example.csv'),'TextType','string');
vals=e{:,7:end};
assert(all(e.record_id([4 8])==1966) && all(e.reset_prediction([4 8])=="two"));
assert(all(e.carry_prediction([4 8])==["six";"two"]) && isequal(vals(4,:),vals(8,:)));
assert(isequal(size(vals),[8 100]) && max(vals(:))<640);
titleAt(a,s,3,10,'a','Three preceding words');
txt(a,311,10,'Same recording',10.5,s.ink);
txt(a,389,10,'Reset',10.5,s.ink);
txt(a,462,10,'Retain all six',10.5,s.ink);
seg(a,[267 267],[3 93],s.line,.65);
seg(a,[353 353],[3 93],s.line,.65);
xc=[82 153 224 311];
for i=1:2
    y=40+(i-1)*38;
    txt(a,3,y-4,['Order ' num2str(i)],10,s.ink,'left');
    txt(a,44,y-5,'...',11,s.ink);
    for k=1:4
        row=(i-1)*4+k;
        c=s.ink;
        if k==4, c=s.blue; end
        x0=xc(k)-31;
        x=x0+(.5:99.5)*.62;
        patch(a,[x0 x x0+62], [y y-vals(row,:)/30 y],c,'EdgeColor','none');
        seg(a,[x0 x0+62],[y y],c,.5);
        txt(a,xc(k),y+8,e.input_word(row),10,c);
    end
    txt(a,389,y-3,e.reset_prediction(i*4),13,s.blue,'center','bold');
    hue=s.red; if i==2, hue=s.blue; end
    txt(a,462,y-3,e.carry_prediction(i*4),13,hue,'center','bold');
end
seg(a,[3 496],[97 97],s.line,.6);
titleAt(a,s,3,111,'b','Accuracy');
txt(a,102,111,'Reset',10,s.ink);
txt(a,102,132,sprintf('%.3f%%',ac(1)),13,s.ink,'center','bold');
txt(a,183,111,'Retain all six',10,s.ink);
txt(a,183,132,sprintf('%.3f%%',ac(2)),13,s.ink,'center','bold');
txt(a,305,111,'Change in percentage points',10,s.ink);
txt(a,305,132,[signed(delta,3) '  (' signed(t.accuracy_pp_lo(2),3) ' to ' signed(t.accuracy_pp_hi(2),3) ')'],11.5,s.ink,'center','bold');
seg(a,[391 391],[103 141],s.line,.55);
txt(a,445,111,'Decisions changed',10,s.ink);
txt(a,445,132,sprintf('%.2f%%',frac(2)),14,s.red,'center','bold');
seg(a,[3 496],[148 148],s.line,.6);
titleAt(a,s,3,161,'c','Decision changes from reset');
titleAt(a,s,225,161,'d','Changes with all six layers retained');
seg(a,[216 216],[154 249],s.line,.55);
xx=@(q) 65+15.9*q;
for k=0:2:6
    seg(a,[xx(k) xx(k)],[175 233],s.faint,.55);
    txt(a,xx(k),244,sprintf('%d%%',k),9.5,s.muted);
end
str={'Retain last','Retain all six'};
for j=1:2
    y=189+29*(j-1);
    c=s.blue; if j==2, c=s.ink; end
    txt(a,3,y,str{j},9.5,s.ink,'left');
    seg(a,[xx(0) xx(frac(j))],[y y],c,.9);
    l=xx(t.flip_rate_lo(j)); r=xx(t.flip_rate_hi(j));
    seg(a,[l r],[y y],c,1.45);
    seg(a,[l l],y+[-4.5 4.5],c,.95);
    seg(a,[r r],y+[-4.5 4.5],c,.95);
    line(a,xx(frac(j)),y,'Marker','o','MarkerSize',5,'MarkerFaceColor',c,'MarkerEdgeColor','w','LineWidth',.45);
    txt(a,209,y,sprintf('%.2f%%',frac(j)),11,c,'right','bold');
end
seg(a,[xx(0) xx(0)],[175 233],s.grey,.65);
seg(a,[xx(0) xx(6.5)],[233 233],s.grey,.65);
x2=@(q) 317+42*q;
for k=0:.5:2
    seg(a,[x2(k) x2(k)],[175 233],s.faint,.55);
    txt(a,x2(k),244,sprintf('%g%%',k),9.5,s.ink);
end
names={'Correct to wrong','Wrong to correct','New wrong class'};
cols=[s.red;s.teal;s.blue];
for j=1:3
    y=184+(j-1)*19;
    txt(a,225,y,names{j},9.5,s.ink,'left');
    fillRect(a,x2(0),y-4.8,split(j)*42,9.6,cols(j,:));
    txt(a,495,y,[grouped(changes(2,j)) sprintf('  (%.3f%%)',split(j))],10,s.ink,'right','bold');
end
seg(a,[x2(0) x2(0)],[175 233],s.grey,.65);
seg(a,[x2(0) x2(2.3)],[233 233],s.grey,.65);
publishPage(f,folder,stem);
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


