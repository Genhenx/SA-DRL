"""Regenerate manuscript figures 3 to 6 and S1 to S2 from numerical records. Use NumPy, Matplotlib and the Arial and Microsoft YaHei fonts."""
from pathlib import Path
import argparse, csv, json
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator, FixedLocator, FuncFormatter, MaxNLocator
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, Circle, FancyArrowPatch, Arc, Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.font_manager import fontManager
from matplotlib.text import Text

OUT=Path(__file__).resolve().parent
dataset=json.loads((OUT/'figure_data.json').read_text(encoding='utf8'))
D,Z,M,R,B,COST,TIME=(dataset[k] for k in ('D','Z','M','R','B','COST','TIME'))
SA='PD-EAC'
BUF='PD-EAC (Risk-Buffered)'
learn=['HOPS','ACT4JS','SPN-CWS','GATES',SA]
methods=['MOHEFT',*learn]
ink='#152D44'
muted='#40596D'
grid='#D5DFE5'
pale='#E2F0FB'
sea='#DBF1ED'
sand='#FAEBD9'
teal='#006961'
blue='#1B5486'
ochre='#975015'
white='#FFFFFF'
tone={'MOHEFT':'#43586B','HEFT':'#43586B','HOPS':'#647785','ACT4JS':'#87609B',
      'SPN-CWS':'#2486AC','GATES':'#C87919',SA:'#00695E',BUF:'#B63C53'}
marks={'MOHEFT':'x','HEFT':'x','HOPS':'s','ACT4JS':'^','SPN-CWS':'D','GATES':'v',SA:'o',BUF:'P'}
styles={'MOHEFT':(0,(1.2,1.6)),'HOPS':(0,(4.5,1.9)),'ACT4JS':(0,(3,1.5,1,1.5)),
        'SPN-CWS':(0,(1.5,1.25)),'GATES':(0,(6,1.3,1.5,1.3)),SA:'-',BUF:'-'}
mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
    "svg.fonttype":"none","pdf.fonttype":42,"ps.fonttype":42,
    "svg.hashsalt":"schedulingfigures",
    "font.size":7.5,"axes.titlesize":8.8,"axes.labelsize":7.8,
    'axes.spines.top':False,'axes.spines.right':False,
    "axes.linewidth":0.65,'axes.edgecolor':'#688194',
    'axes.labelcolor':ink,"axes.titlecolor":ink,'axes.labelpad':3.5,
    'xtick.labelsize':7.2,'ytick.labelsize':7.2,'xtick.color':muted,'ytick.color':muted,
    'xtick.major.pad':2.3,'ytick.major.pad':2.3,'xtick.major.size':2.5,'ytick.major.size':2.5,
    'xtick.major.width':.6,'ytick.major.width':.6,
    "legend.frameon":False,"legend.fontsize":7.3,'legend.handlelength':2.4,
    'legend.handletextpad':.5,'legend.columnspacing':1.35,'legend.borderpad':0,
    'legend.labelcolor':ink,'text.color':ink,'mathtext.fontset':'dejavusans',
    'hatch.linewidth':.45,'lines.solid_capstyle':'round','axes.unicode_minus':True,
    'savefig.facecolor':'white','figure.facecolor':'white','path.simplify':False,
})
def tr(en,cn):
    return cn if ZH else en
def lab(a):
    return {SA:'SA-DRL',BUF:tr('SA-DRL + buffer','SA-DRL + 裕量')}.get(a,a)
def tint(c,r=.70):
    return 1-(1-np.array(to_rgb(c)))*(1-r)
def canvas(w,h):
    return plt.figure(figsize=(w/72,h/72),dpi=300)
def axes(fig,x,y,w,h,gridaxis='y'):
    W,H=fig.get_size_inches()*72
    ax=fig.add_axes([x/W,1-(y+h)/H,w/W,h/H])
    ax.set_axisbelow(True)
    if gridaxis: ax.grid(axis=gridaxis,linewidth=.5,color=grid)
    return ax
def write(fig,x,y,text,size=8,bold=False,c=ink,ha='left',va='center',**kw):
    W,H=fig.get_size_inches()*72
    return fig.text(x/W,1-y/H,text,size=size,weight='bold' if bold else 'normal',
                    color=c,ha=ha,va=va,**kw)
def panel(fig,x,y,key,title,size=8.8,col=ink):
    write(fig,x,y,key,10.8,True,col)
    write(fig,x+12,y+.3,title,size,True,col)
def lineopts(a,md=3.5):
    return dict(color=tone[a],ls=styles[a],lw=1.45 if a in [SA,BUF] else 1.0,
                marker=marks[a],ms=md if a!='SPN-CWS' else md*.85,
                mec=tone[a],mew=.7,mfc=tone[a] if a in [SA,BUF] else 'white')
def handle(a,markers=True):
    kw=lineopts(a)
    if not markers or a=='MOHEFT':kw['marker']=''
    return Line2D([],[],**kw,label=lab(a))
def legend(fig,items,x,y,ncol=None,sz=7.3,gap=1.35,**opts):
    W,H=fig.get_size_inches()*72
    return fig.legend(handles=items,ncol=ncol or len(items),loc='center',bbox_to_anchor=(x/W,1-y/H),
                      fontsize=sz,columnspacing=gap,borderaxespad=0,**opts)
def save(fig,stem):
    tag=stem+('_zh' if ZH else '')
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    fw,fh=fig.canvas.get_width_height()
    for t in fig.findobj(match=Text):
        if not t.get_text().strip() or not t.get_visible(): continue
        x0,y0,x1,y1=t.get_window_extent(renderer).extents
        if x0 < -1 or x1 > fw+1 or y0 < -1 or y1 > fh+1:
            print('CHECK BOUNDS',tag,t.get_text(),np.round([x0,y0,x1,y1],2),fw,fh)
    fig.savefig(OUT/(tag+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
def training():
    f=canvas(480,294)
    workflows=['CyberShake_100','WfC_Varloc_271','AutonomousDriving_80']
    titles=['CyberShake 100','Varloc 271',tr('Autonomous driving 80','自动驾驶 80'),tr('SA-DRL pretraining','SA-DRL 预训练')]
    legend(f,[handle(a) for a in methods],239,7,gap=1.36,sz=7.7)
    xx=np.linspace(0,239,48).round().astype(int)+1
    for i in range(4):
        x=0 if i%2==0 else 241
        y=22+138*(i//2)
        panel(f,x+1,y+5,'abcd'[i],titles[i])
        left=x+33.5
        ax=axes(f,left,y+17,182 if i==3 else 194,91)
        if i<3:
            rec=M[workflows[i]]
            ax.set_yscale('log')
            ticks=([1,3,10,30,100],[.45,.6,.8,1,1.5,2],[1,3,10,30,100])[i]
            bounds=([.57,170],[.405,2.12],[.72,150])[i]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set(xlim=(-3,244),ylim=bounds,xticks=[1,60,120,180,240])
            ax.set_ylabel(tr('Mean penalized score','平均综合得分'))
            ax.set_xlabel(tr('Schedule evaluations','方案评价次数'))
            fixed=rec['algorithms']['MOHEFT']['j_sla']['mean']
            ax.axhline(fixed,ls=styles['MOHEFT'],lw=1.05,color=tone['MOHEFT'])
            for j,a in enumerate(learn):
                ys=np.array(rec['meta']['mean_history'][a])
                assert len(ys)==48 and (ys>0).all() and ys.min()>bounds[0] and ys.max()<bounds[1]
                if a==SA:
                    # The logger writes a batch's retained score at all its evaluation
                    # indices. Only the actual end of each batch is observable.
                    ends=np.array([12,*range(22,233,10),240])
                    batch=ends[np.searchsorted(ends,xx)]
                    by_end=[]
                    for end in ends:
                        vals=ys[batch==end]
                        assert vals.size and np.ptp(vals)<1e-7
                        by_end.append(vals[0])
                    ax.plot(ends,by_end,markevery=(0,4),drawstyle='steps-post',**lineopts(a,3.1))
                else:
                    ax.plot(xx,ys,markevery=(j+1,9),**lineopts(a,3.0))
            
        else:
            rec=D['exp6_general_offline_pretrain']['train_summary'][SA]
            xtrain=np.arange(10,321,10)
            l1=rec['mean_curve_sla_pct']
            l2=rec['mean_curve_lambda']
            # Two separate scales, each labelled in its series colour.
            ax.plot(xtrain,l1,'o-',lw=1.25,ms=2.8,mew=.4,mfc=white,color=teal)
            ax.set(xlim=(3,327),xticks=[10,80,160,240,320],ylim=(-3,103),yticks=range(0,101,20))
            ax.tick_params(axis='y',colors=teal)
            ax.set_xlabel(tr('Pretraining evaluations','预训练评价次数'))
            ax2=ax.twinx()
            ax2.spines['right'].set_visible(True)
            ax2.set(ylim=(3.5,7.5),yticks=[4,5,6,7])
            ax2.tick_params(axis='y',colors=ochre)
            ax2.plot(xtrain,l2,'s--',lw=1.05,ms=2.6,color=ochre)
            ax.set_ylabel(tr('Deadlines met (%)','截止期满足率 (%)'),color=teal)
            ax2.set_ylabel(tr('Penalty weight λ','惩罚权重 λ'),color=ochre,labelpad=2)
    save(f,'fig3_training')
def cost():
    f=canvas(480,250)
    tasks=['Montage_100','CyberShake_100','Montage_250','WfC_Varloc_271','VideoAnalytics_100','DynamicStream_4WFs']
    names=['Montage 100','CyberShake 100','Montage 250','Varloc 271',tr('Video analytics 100','视频分析 100'),tr('Staggered releases','错时释放')]
    handles=[Line2D([],[],lw=1.1,ls=styles['MOHEFT'],color=tone['MOHEFT'],label='MOHEFT')]
    handles.extend([Patch(facecolor=tint(tone[a],.54),edgecolor=tone[a],label=lab(a),lw=.85) for a in learn])
    legend(f,handles,240,7.5,sz=7.6,gap=1.55,handlelength=1.75)
    for i,w in enumerate(tasks):
        x=160*(i%3)
        y=23+114*(i//3)
        panel(f,x+1,y+4,'abcdef'[i],names[i],8.7)
        ax=axes(f,x+29,y+17,125,85)
        fixed=M[w]['algorithms']['MOHEFT']['cost']['mean']
        ax.axhline(fixed,color=tone['MOHEFT'],ls=styles['MOHEFT'],lw=1.05,zorder=1.5)
        for j,a in enumerate(learn):
            data=np.array([float(b['cost_USD']) for b in COST if b['workflow']==w and b['algorithm']==lab(a)])
            assert len(data)==30 and np.isfinite(data).all()
            cc=tone[a]
            ax.boxplot(data,positions=[j],widths=.64,whis=1.5,showfliers=True,patch_artist=True,
                       boxprops=dict(facecolor=tint(cc,.54),edgecolor=cc,lw=.88),
                       medianprops=dict(color=ink,lw=1.1),
                       whiskerprops=dict(color=cc,lw=.84),
                       capprops=dict(color=cc,lw=.84),
                       flierprops=dict(marker='o',markerfacecolor='white',markersize=2.65,
                                       markeredgewidth=.7,markeredgecolor=cc))
        ax.set(xlim=(-.58,4.58),xticks=[])
        ax.spines['bottom'].set_visible(False)
        ax.set_ylabel(tr('Cost (USD)','成本（美元）'),labelpad=2)
        ax.margins(y=.09)
        lo,hi=ax.get_ylim()
        ax.set_yticks([v for v in MaxNLocator(nbins=5).tick_values(lo,hi) if lo<=v<=hi])
    save(f,'figS1_cost')
def zero():
    f=canvas(480,227)
    panel(f,1,6,'a',tr('Mean penalized score on held-out workflows','测试工作流的平均综合得分'))
    panel(f,303,6,'b',tr('Solver time on large workflows','大规模工作流的调度耗时'))
    rows=list(Z)
    labels=[w.replace('WfC_','').replace('_',' ') for w in rows]
    labels[-2:]=[tr('Driving 80','自动驾驶 80'),tr('Industrial control 120','工业控制 120')]
    alg=['HEFT',*learn]
    matrix=np.array([[Z[w]['algorithms'][a]['j_sla']['mean'] for a in alg] for w in rows])
    assert np.all(matrix>0) and matrix.max()<22
    # Two-sided log transform centred on HEFT. Every cell also has a numeric value.
    cols=LinearSegmentedColormap.from_list('reference',[(0,'#00675F'),(.5,'#F2F5F7'),(1,'#9E4B1C')],N=512)
    left=79
    ax=axes(f,left,32,213,174,None)
    def color(x):
        if x <= 0: raise ValueError('A nonpositive score cannot use a logarithmic color scale')
        y=np.log(x)
        return cols(.5+.5*(y/np.log(22) if y>0 else y/np.log(1/.4)))
    for i,row in enumerate(matrix):
        for j,v in enumerate(row):
            fc=color(v)
            ax.add_patch(Rectangle((j-.5,i-.5),1,1,fc=fc,ec=white,lw=1))
            rgb=np.asarray(fc[:3]); lum=np.dot(np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4),[.2126,.7152,.0722])
            txtcolor='#0D2134' if lum>.218 else white
            ax.text(j,i+.022,f'{v:.3f}',ha='center',va='center',size=7.4,
                    weight='bold' if v==min(row) else 'normal',color=txtcolor)
    ax.set(xlim=(-.5,5.5),ylim=(13.5,-.5),xticks=np.arange(6),yticks=np.arange(14))
    ax.set_xticklabels(list(map(lab,alg)),fontsize=6.9,weight='bold')
    ax.set_yticklabels(labels,fontsize=7.2)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=3.1)
    for sp in ax.spines.values():sp.set_visible(False)
    for y in [8.5,11.5]:ax.axhline(y,lw=.7,color='#B9CBD7')
    for j,(s,c) in enumerate([(tr('Below HEFT','低于 HEFT'),teal),(tr('HEFT = 1','HEFT = 1'),'#C4D0DB'),(tr('Above HEFT','高于 HEFT'),ochre)]):
        x=left+5+j*72
        f.add_artist(Rectangle((x/480,6/227),.017,.033,fc=c,ec='none',transform=f.transFigure))
        write(f,x+11,217.2,s,7.3)
    big=['Montage_1000','CyberShake_1000','WfC_BWA_1004']
    order=[SA,'SPN-CWS','ACT4JS','GATES','HOPS','MOHEFT']
    times=[np.mean([Z[w]['algorithms'][a]['infer_ms']['mean'] for w in big]) for a in order]
    ax=axes(f,346,31.5,128,168,'x')
    bars=ax.barh(np.arange(6),times,color=[tone[a] for a in order],height=.50)
    bars[-1].set_facecolor('white')
    bars[-1].set_edgecolor(tone['MOHEFT'])
    bars[-1].set_hatch('/////')
    ax.set(xlim=(0,5000),ylim=(5.55,-.55),xticks=[0,1000,2000,3000,4000],yticks=np.arange(6))
    ax.set_yticklabels(list(map(lab,order)),fontsize=7.5)
    ax.tick_params(axis='y',length=0)
    for i,t in enumerate(times):
        ax.text(t+125,i,f'{t:,.0f}',size=7.4,ha='left',va='center',color=ink,weight='bold' if i==0 else 'normal')
    ax.set_xlabel(tr('Mean solver time (ms)','平均调度耗时（ms）'))
    ax.axhline(4.5,lw=.7,color=muted,ls=':')
    write(f,410,21,tr('1,000–1,004 tasks','1,000 至 1,004 个任务'),7.3,False,muted,'center')
    save(f,'fig4_zeroshot')


def robust():
    f=canvas(480,155)
    legend(f,[Line2D([],[],label=lab(a),**lineopts(a)) for a in [*methods,BUF]],240,7.3,sz=7.0,gap=1.35,handlelength=2.2)
    driving='AutonomousDriving_80'
    cyber='CyberShake_100'
    cases=[(tr('Autonomous driving','自动驾驶'),tr('Cost (USD)','成本（美元）'),[11.6,15.4],[12,13,14,15]),
           ('CyberShake 100',tr('Deadlines met (%)','截止期满足率 (%)'),[-3,103],[0,25,50,75,100]),
           (tr('Autonomous driving','自动驾驶'),tr('Mean penalized score','平均综合得分'),[.84,1.73],[.9,1.1,1.3,1.5,1.7])]
    for i,(title,ylabel,lim,ticks) in enumerate(cases):
        x=i*160.0
        panel(f,x+1,25.3,'abc'[i],title)
        ax=axes(f,x+30,40,123,86)
        if i==0:
            xs=[1.10,1.25,1.50]
            keys=['110','125','150']
            ax.set_xlabel(tr('Deadline factor','截止期系数'))
        else:
            keys=list(R[cyber])
            xs=[float(s) for s in keys]
            ax.set_xlabel(tr('Noise level','扰动强度')+' σ')
        for a in (methods if i==0 else [*methods,BUF]):
            if i==0:ys=[B[driving+'_ad'+suffix][a]['cost']['mean'] for suffix in keys]
            else:ys=[R[[cyber,driving][i-1]][s][a][['mc_sla_rate','mc_j_sla'][i-1]]['mean'] for s in keys]
            assert min(ys)>=lim[0] and max(ys)<=lim[1]
            ax.plot(xs,ys,**lineopts(a,3.65))
        ax.set(ylabel=ylabel,ylim=lim,yticks=ticks,xticks=xs)
        ax.set_xticklabels([f'{x:.2f}' for x in xs])
    save(f,'fig5_robustness')

def runtime():
    f=canvas(480,149)
    legend(f,[handle(a) for a in learn],240,7.5,sz=8.6,gap=2.2)
    ax=axes(f,36,20,427,94)
    xs=np.arange(4)
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(FixedLocator([3,5,10,20,50,100,200]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    ax.yaxis.set_minor_locator(NullLocator())
    for a in learn: ax.plot(xs,[t[a] for t in TIME.values()],**lineopts(a,4.6))
    ax.set(xlim=(-.22,3.22),ylim=(2.6,230),xticks=xs,ylabel='Mean solver time (s)')
    ax.set_xticklabels([f"{k}  (n = {v['n']})" for k,v in TIME.items()],size=8.3)
    ax.set_xlabel('Tasks per scenario',size=8.6)
    save(f,'figS2_runtime')

def paired():
    from matplotlib import transforms
    with (OUT.parent/'analysis'/'paired_results.csv').open(encoding='utf-8-sig') as file:
        dat=list(csv.DictReader(file))
    ink,slate = '#132743','#4b617a'
    studies=['CyberShake_100','WfC_Varloc_271','AutonomousDriving_80','DynamicStream_4WFs']
    names=['CyberShake 100','Varloc 271',tr('Driving 80','自动驾驶 80'),tr('Staggered 250','错时释放 250')]
    sel=[('No elite imitation',tr('Without elite imitation','关闭精英模仿'),'#007962','o'),
         ('Equal weights (A2)',tr('Equal delay weights','轨迹内等权'),'#345789','s'),
         ('Random supplement',tr('Random supplement','随机补充候选'),'#B35715','D')]
    fig=plt.figure(figsize=(11.35,5.30),facecolor='white')
    ax=fig.add_axes([.195,.105,.371,.81])
    ax.set(xlim=(-1.15,3.84),ylim=(-.60,13.43),yticks=[],xticks=[-1,0,1,2,3])
    ax.tick_params(labelsize=11)
    ax.spines[['left','right','top']].set_visible(False)
    ax.spines['bottom'].set_color('#8897a9')
    ax.set_xlabel(tr('Reduction in mean $J_{\\mathrm{SLA}}$ (%)','平均综合得分降幅 (%)'),color=ink,labelpad=4,fontsize=11.7)
    tt=transforms.blended_transform_factory(fig.transFigure,ax.transData)
    def txt(x,y,st,size=11.6,weight='normal',c=ink,ha='left'):
        ax.text(x,y,st,fontsize=size,fontweight=weight,color=c,va='center',ha=ha,transform=tt,clip_on=False)
    for x in [-1,0,1,2,3]:
        ax.axvline(x,color='#687B8E' if x==0 else '#DFE5EA',lw=1 if x==0 else .65,zorder=0,ls='-' if x==0 else (0,(3,3)))
    for x,a,h in [(.014,tr('Workload / control','场景与对照配置'),'left'),(.3805,tr('Change relative to control','相对对照的得分降幅'),'center'),(.684,tr('Reduction [95% CI]','降幅 [95% 置信区间]'),'center'),(.847,tr('W / T / L','胜 / 平 / 负'),'center'),(.948,tr('Holm p','校正后 p'),'center')]:
        txt(x,14.14,a,11.6,'bold',ink,h)
    ax.plot([.011,.989],[13.62,13.62],color=ink,lw=1.05,clip_on=False,transform=tt)
    for i,sid in enumerate(studies):
        y0=13.04-i*3.50
        ax.add_patch(Rectangle((.011,y0-.367),.978,.734,facecolor='#EDF2F6',edgecolor='none',transform=tt,clip_on=False,zorder=1))
        txt(.015,y0,names[i],11.6,'bold')
        for j,(key,label,clr,mk) in enumerate(sel):
            row=next(r for r in dat if r['scenario']==sid and r['control']==key)
            y=y0-.838-.87*j
            x,l,h=[float(row[k]) for k in ('reduction_pct','ci_low_pct','ci_high_pct')]
            p=row['adjusted_p']
            ps='—' if not p else ('<0.0001' if float(p)<.0001 else f'{float(p):.4f}')
            bold='bold' if (p and float(p)<.05) else 'normal'
            txt(.023,y,label,11,'normal',clr)
            if p:
                ax.errorbar(x,y,xerr=[[x-l],[h-x]],fmt=mk,color=clr,markersize=6,capsize=3,lw=1.55,zorder=2)
            else:
                ax.plot(0,y,marker=mk,color=clr,mfc='white',mew=1.25,ms=6)
            def fx(v):
                return f'{abs(v):.2f}' if v>=0 else f'−{abs(v):.2f}'
            txt(.684,y,f'{fx(x)}  [{fx(l)}, {fx(h)}]' if p else tr('All pairs tied','全部配对相等'),11.4,'normal',ink if p else slate,'center')
            txt(.847,y,' / '.join(row[k] for k in ('W','T','L')),11.4,'normal',ink,'center')
            txt(.948,y,ps,11.4,bold,clr if bold=='bold' else ink,'center')
    save(fig,'fig6_ablation')

if __name__=='__main__':
    for ZH in (False,True):
        if ZH:mpl.rcParams['font.family']=['Arial','Microsoft YaHei','DejaVu Sans']
        training()
        zero()
        robust()
        paired()
        if not ZH:
            cost()
            runtime()
