"""Regenerate two x4 comparisons. Uncertainty is over training seeds.
Text and layout coordinates use points. All PSNR values use dB.
"""
import argparse
import os
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from x4_sota_data import ROOT, SIZES, compare, write_csv

width_mm = 183
W = width_mm * 72 / 25.4
INK, SUB, MUTED = '#122F45', '#405E72', '#506A7C'
ACCENT, WARM, GRID, PALE, PAPER = '#006B60', '#99411C', '#D7E2E7', '#DEF2EC', '#F0F5F7'
ORDER = ['MAN','ours','parent','EMA','RLFN','Graphene','IMDN','PLKSR-tiny','SST']
FONTS = ['Microsoft YaHei','Noto Sans CJK SC','Source Han Sans SC','PingFang SC','SimHei']

def setup():
    families = {entry.name for entry in font_manager.fontManager.ttflist}
    font = os.getenv('SOTA_CJK_FONT') or next((f for f in FONTS if f in families),None)
    if not font:
        raise SystemExit('Install a Chinese sans-serif font or set SOTA_CJK_FONT to its family name.')
    mpl.rcParams.update({'font.family':font,'font.size':7.4,'font.weight':'normal',
                         'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
                         'svg.hashsalt':'cust-s-x4','axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.spines.bottom':False,
                         'axes.linewidth':.55,'axes.labelcolor':SUB,'xtick.color':SUB,'ytick.color':SUB,
                         'xtick.labelsize':6.6,'ytick.labelsize':6.6,'text.color':INK,
                         'figure.facecolor':'white','savefig.facecolor':'white','savefig.dpi':320})

class Page:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W/72, h/72))
    def text(self,x,y,label,size=7.4,color=INK,bold=False,align='left'):
        return self.fig.text(x/W,1-y/self.h,label,fontsize=size,va='center',ha=align,
                             color=color,weight='bold' if bold else 'normal')
    def box(self,x,y,w,h,color):
        self.fig.add_artist(Rectangle((x/W,1-(y+h)/self.h),w/W,h/self.h,
                                     transform=self.fig.transFigure,facecolor=color,
                                     edgecolor='none',zorder=-2))
    def line(self,y,color=GRID,lw=.55,x=14,x2=W-14):
        self.fig.add_artist(Line2D([x/W,x2/W],[1-y/self.h]*2,color=color,
                                   linewidth=lw,transform=self.fig.transFigure,zorder=-1))
    def axes(self,x,y,w,h):
        a = self.fig.add_axes([x/W,1-(y+h)/self.h,w/W,h/self.h])
        a.set_axisbelow(True)
        a.tick_params(axis='both',which='both',length=0,pad=4)
        a.minorticks_off()
        return a
    def export(self,dest,stem):
        self.fig.savefig(dest/(stem+'.png'), dpi=320)
        self.fig.savefig(dest/(stem+'.pdf'), metadata={'CreationDate':None})
        self.fig.savefig(dest/(stem+'.svg'), metadata={'Date':None})
        self.fig.savefig(dest/(stem+'.tiff'), dpi=320, pil_kwargs={'compression':'tiff_lzw'})
        plt.close(self.fig)

def scatter(p,loc):
    p.text(14,79,'a   参数量与五集平均 PSNR（dB）',9.0,INK,True)
    p.text(14,92,'横轴为对数刻度，浅绿色区域表示参数量低于 20 万',6.9,SUB)
    a = p.axes(38,106,225,117)
    if any(loc[k]['params']<=0 for k in ORDER):
        raise ValueError('Log scale requires strictly positive parameter counts')
    a.set_xscale('log')
    a.set_xlim(.095,65)
    a.set_ylim(28.60,31.04)
    a.set_xticks([.1,.2,.5,1,2,5,10,20,50],['0.1','0.2','0.5','1','2','5','10','20','50'])
    a.set_yticks([29,29.5,30,30.5,31],['29.0','29.5','30.0','30.5','31.0'])
    a.minorticks_off()
    a.grid(axis='y',color=GRID,linewidth=.55)
    a.axvspan(.095,.2,color=PALE,alpha=.65,linewidth=0,zorder=0)
    p.text(151,247,'参数量（百万）',7,SUB,align='center')
    labels = {
        'MAN':(.105,28.674,'MAN-tiny'), 'ours':(.110,29.72,'CUST-S'),
        'parent':(.55,29.58,'八块版'), 'EMA':(.55,29.29,'CUST-Small EMA'),
        'RLFN':(.236,29.125,'RLFN-cut'), 'IMDN':(.61,28.715,'IMDN'),
        'Graphene':(.835,29.89,'Graphene-light'),
        'PLKSR-tiny':(2.86,29.11,'PLKSR-tiny'), 'SST':(3.9,30.81,'SST-XL+')}
    for key in ORDER:
        r = loc[key]
        x,y = r['params']/1e6,r['macro_psnr']
        color = ACCENT if key=='ours' else (INK if key in ['parent','EMA'] else MUTED)
        marker = {'ours':'D','parent':'s','EMA':'o','SST':'^'}.get(key,'o')
        a.scatter([x],[y],marker=marker,s=31 if key=='ours' else 17,c=color,
                  zorder=4,edgecolors='white',linewidths=.55)
        tx,ty,lab = labels[key]
        args = dict(arrowstyle='-',color=color,lw=.58,shrinkA=1,shrinkB=2.1) if key in ['ours','parent','EMA','SST'] else None
        a.annotate(lab,(x,y),xytext=(tx,ty),ha='left',va='center',fontsize=6.8,
                   color=color,fontweight='bold' if key=='ours' else 'normal',arrowprops=args)
    a.axhline(28.6,linewidth=.65,color=SUB,clip_on=False)

def loss_plot(p,losses):
    p.text(284,79,'b   PSNR 损失（八块版 − CUST-S）',9,INK,True)
    p.text(284,92,'点为跨种子的测试均值，误差线为 ±1 个样本标准差',6.9,SUB)
    a = p.axes(330,106,136,117)
    a.set_xlim(0,.156)
    a.set_ylim(-.54,5.54)
    a.set_yticks(range(6),list(SIZES)+['五集均值'])
    a.invert_yaxis()
    a.set_xticks([0,.05,.1,.15],['0','0.05','0.10','0.15'])
    a.grid(axis='x',color=GRID,linewidth=.55)
    a.axvline(.15,color=WARM,linewidth=.8,linestyle=(0,(3,2)))
    a.axhspan(4.54,5.48,facecolor=PALE,zorder=-1)
    mu = losses.mean(axis=0)
    for i,(m,s) in enumerate(zip(mu,losses.std(axis=0,ddof=1))):
        color = ACCENT if i==5 else WARM if i==np.argmax(mu[:5]) else SUB
        a.hlines(i,0,m,color=color,linewidth=1.05,alpha=.55)
        a.errorbar([m],[i],xerr=[s],fmt='o',markersize=3.2,capsize=2.4,color=color,
                   linewidth=1,capthick=.8,zorder=4)
        p.text(W-15,106+117*(i+.54)/6.08,f'{m:.4f}',7.4,color,i==5,'right')
    p.text(398,247,'PSNR 损失（dB）',7,SUB,align='center')
    a.get_yticklabels()[-1].set_color(ACCENT)
    a.get_yticklabels()[-1].set_fontweight('bold')

def grid(p, entries, y, step, literature=False):
    xpos = [18,150,199,247,295,345,398,454,W-18]
    heads = ['模型','参数量',*SIZES,'平均 PSNR','平均 SSIM']
    p.box(14,y-step/2,W-28,step,INK)
    for i,h in enumerate(heads):
        p.text(xpos[i],y,h,6.9,'white',True,'right' if i else 'left')
    for n,r in enumerate(entries,1):
        our = r['name']=='CUST-S'
        lit = r['kind']=='paper'
        yc = y+n*step
        if our or n%2==0:
            p.box(14,yc-step/2,W-28,step,PALE if our else PAPER)
        if our:
            p.box(14,yc-step/2,2,step,ACCENT)
        name = r['name']
        if not lit:
            if name=='CUST-296K':name='八块版  CUST-296K'
            if name=='SST-XL+':name='SST-XL+ *'
            if our and literature:name='CUST-S（本机）'
        pars = f"{r['params']:,}"
        if lit:
            pars = (f"{r['params']/1e6:.1f} M" if r['params']>=1e6 else f"{r['params']/1000:g} K")
        vals = [name,pars,*[format(r[ds+'_psnr'],'.2f' if lit else '.3f') for ds in SIZES],
                f"{r['macro_psnr']:.3f}",f"{r['macro_ssim']:.4f}"]
        for i,v in enumerate(vals):
            p.text(xpos[i],yc,v,7.25 if i==0 else 7.55,ACCENT if our else INK,
                   our or i==7,'right' if i else 'left')
    end = y+(len(entries)+.5)*step
    p.line(end)
    return end

def local_page(dest,loc,losses,fps,summary):
    p = Page(548)
    s,ema = loc['ours'],loc['EMA']
    draft = '' if summary['complete'] else '草稿  /  '
    n = len(losses)
    p.text(14,16,draft+'本机复测     /     双三次 ×4     /     328 张测试图',7.5,ACCENT,True)
    p.text(W-14,16,f'{n} 个训练种子     ·     固定初始化',7.3,SUB,False,'right')
    p.text(14,36,'CUST-S 与代表性超分模型的画质对比',14.1,INK,True)
    p.text(14,54,f"相较 CUST-Small EMA，CUST-S 减少 {100*(1-s['params']/ema['params']):.1f}% 参数，五集等权 PSNR 低 {ema['macro_psnr']-s['macro_psnr']:.3f} dB。",8.5,SUB)
    p.line(65)
    scatter(p,loc)
    loss_plot(p,losses)
    p.line(259)
    p.text(14,273,'c   各测试集 PSNR（dB）及五集等权均值',9.0,INK,True)
    p.text(W-14,273,'按参数量从小到大排列',7.1,SUB,False,'right')
    end = grid(p,[loc[k] for k in ORDER],292,17)
    p.text(14,end+14,f"相对八块版，平均损失为 {losses[:,-1].mean():.5f} ± {losses[:,-1].std(ddof=1):.5f} dB。虚线标出 0.15 dB 目标，单图损失可能更高。",7.4,ACCENT,True)
    p.text(14,end+30,'同一批图像，单次前向，RGB 量化至 8 位后裁边 4 像素，按 BT.601 Y 评分。不同模型的训练数据与监督方式有差异。',6.95,SUB)
    p.text(14,end+43,'* SST-XL+ 的注意力使用 BF16，其余计算使用 FP32。CUST-S 使用八块版和 SST-XL+ 的输出辅助训练。',6.95,SUB)
    p.line(end+55)
    p.text(14,end+69,'推理速度',7.75,INK,True)
    for x,res in [(76,'720p'),(282,'1080p')]:
        orig,fast = fps[res,'parent_fast'], fps[res,'fast']
        p.text(x,end+69,f"{res}    {float(orig['fps']):.2f} → {float(fast['fps']):.2f} FPS    (+{float(fast['matched_gain']):.1f}%)",7.8,ACCENT,True)
    p.text(14,end+83,'RTX 3090，FP32，八块版与原 S 版均使用 CUDA 优化。速度取自原部署实测，本轮随机种子实验只复测画质。',6.95,SUB)
    p.export(dest,'cust-s-x4-local')

def literature_page(dest,loc,papers,summary):
    p = Page(420)
    p.text(14,16,('' if summary['complete'] else '草稿  /  ')+'文献对照     /     双三次 ×4     /     公开结果',7.5,ACCENT,True)
    p.text(W-14,16,'K = 千参数     ·     M = 百万参数',7.2,SUB,False,'right')
    p.text(14,37,'从轻量模型到大模型的公开成绩',14.1,INK,True)
    p.text(14,56,'各测试集列为论文报告的 PSNR（dB）。绿色行取自本机复测，供定位参数规模和画质。',8.1,SUB)
    entries = sorted([*papers.values(),loc['ours']],key=lambda r:r['params'])
    end = grid(p,entries,81,19,True)
    p.text(14,end+18,'如何解读这些差距',8.3,INK,True)
    p.text(14,end+34,'每个测试集权重均为 20%。文献均值由已舍入的公开数字计算，不能用末位小数判断模型优劣。',7.45,SUB)
    p.text(14,end+48,'训练数据、教师监督、权重和推理精度存在差异。表中仅列代表性方法，论文出处及逐集 SSIM 见配套数据。',7.45,SUB)
    p.text(14,end+62,f"CUST-S 采用 {summary['n']} 次训练的均值。八块版、CUST-Small EMA、Graphene-light 和 SST-XL+ 的同图对比见本机复测图。",7.45,SUB)
    p.export(dest,'cust-s-x4-literature')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft',action='store_true',help='Preview in .runtime only')
    args=parser.parse_args()
    loc,papers,losses,fps,summary=compare(args.draft)
    dest=ROOT/('.runtime/figure-preview' if args.draft else 'reports/sota')
    dest.mkdir(parents=True,exist_ok=True)
    setup()
    local_page(dest,loc,losses,fps,summary)
    literature_page(dest,loc,papers,summary)
    if not args.draft:
        from x4_sota_report import report
        for name,data in [('local',loc),('literature',papers)]:
            write_csv(dest/(name+'.csv'),sorted(data.values(),key=lambda r:r['params']))
        report(dest,loc,papers,losses,summary)
    print(dest,summary['n'],'runs',loc['ours']['macro_psnr'],loc['ours']['macro_psnr_sd'])

if __name__=='__main__':
    main()
