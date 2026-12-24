"""Four-block inference and optional JEPA branch; shares the prior SVG primitives."""
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'compact/architecture'))
sys.path.insert(0,str(ROOT.parents[3]/'tools'))
from draw import Fig,rect,text,line,INK,LINE,TEAL,BLUE,PLUM,SLATE,GOLD,ICE,REG,HEAD,MUTED,shape


def trace():
    import torch
    from x4_four import load_four,PARAMS,setup,count
    from train_x4 import digest
    setup()
    path=ROOT.parent/'four_x4.pt'
    if not path.is_file():path=ROOT.parent/'prune/cut_1278.pt'
    m=load_four(path)
    core=m.core
    b=core.feats[0]
    params=[count(t) for t in [core.to_feat,core.feats,core.upconv1,core.upconv2,core.last_conv]]
    assert sum(params)==count(m)==PARAMS
    assert len(core.feats)==4 and all(count(q)==28665 for q in core.feats)
    sub=[4*count(t) for t in [b.cust,b.meda,b.mid_conv]]
    assert sum(sub)==params[1]
    x=torch.rand(1,3,180,320)
    shapes={}
    def hook(name):
        def record(mod,args,res):shapes.setdefault(name,[]).append(list(res.shape))
        return record
    handles=[getattr(core,k).register_forward_hook(hook(k)) for k in ('to_feat','feats','upconv1','upconv2','pixel_shuffle','last_conv')]
    with torch.inference_mode():y=m(x)
    for handle in handles:handle.remove()
    assert torch.isfinite(y).all() and list(y.shape)==[1,3,720,1280]
    assert shapes['pixel_shuffle']==[[1,30,360,640],[1,30,720,1280]]
    record=dict(weight=path.name,sha=digest(path),independent=PARAMS,modules=params,parts=sub,
                input=list(x.shape),output=list(y.shape),activations=shapes)
    (ROOT/'trace.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    return record


def draw(d):
    stem,trunk,u1,u2,last=d['modules']
    n=d['independent']
    f=Fig(str(ROOT/'layout'),'CUST-181K ×4   四主块结构',f'{n:,} 个参数    /    比八主块减少 {1-n/296013:.2%}',
          '四个独立主块在原分辨率上运行。进行 JEPA 训练时，冻结的八主块教师提供目标表征，四主块学生从可见上下文预测遮挡位置。推理只执行 A。')
    f.spec['meta']['id']='cust-four-overview'
    f.spec['meta']['system']['name']='CUST-181K ×4'
    f.spec['meta']['figure_kind']='whole-system'
    f.panel('a','单图推理',42,'框内末行为参数量    /    尺寸为通道 × 高 × 宽')
    y=80
    f.port('lr',25,y,'输入','RGB')
    f.box('stem',52,60,45,40,SLATE,['3×3 卷积','3 → 30',f'{stem:,}'])
    g=f.node('trunk','主块 × 4')
    rect(g,111,60,56,40,TEAL[0],TEAL[1])
    text(g,139,70.5,'主块 × 4',HEAD,TEAL[2],True)
    for i in range(4):rect(g,117+i*11.5,75.5,9.5,9.5,TEAL[3],r=1.)
    text(g,139,95,f'{trunk:,}',REG,TEAL[2],True)
    f.add('skip',180,y)
    for i,(x,k) in enumerate(((193,u1),(255,u2)),1):
        f.box('up'+str(i),x,60,53,40,GOLD,[f'上采样 {i}','30→120→30',f'{k:,}'])
    f.box('head',315.5,60,41,40,SLATE,['3×3 卷积','30 → 3',f'{last:,}'])
    f.add('rgb-sum',367,y)
    f.box('correct',379,60,47,40,ICE,['一致性校正','限幅回投','0 参数'],title=REG)
    f.port('sr',458,y,'输出','RGB')
    f.connect(['lr','stem','trunk','skip','up1','up2','head','rgb-sum','correct','sr'],
              [(10,36),(52,97),(111,167),(174.7,185.3),(193,246),(255,308),(315.5,356.5),(361.7,372.3),(379,426),(446,479)],y)
    f.edge('stem','skip',[(104,y),(104,52),(180,52),(180,74.7)],junction=True)
    f.edge('lr','rgb-sum',[(45,y),(45,122),(367,122),(367,85.3)],junction=True)
    f.edge('lr','correct',[(45,122),(45,135),(402.5,135),(402.5,100)],junction=True)
    t=d['activations']
    for i,(x,item) in enumerate(zip([25,74.5,139,219.5,281.5,336,458],
            [d['input'],t['to_feat'][0],t['feats'][0],*t['pixel_shuffle'],t['last_conv'][0],d['output']])):
        f.note('s'+str(i),x,110,shape(item),color=INK)
    f.note('bilinear',210,119,'双线性插值 ×4')
    f.note('projection',218,132,'校正时使用原始低清图')
    f.panel('b','JEPA 辅助训练',157,'超分和遮挡预测共用四主块学生，教师和预测器仅用于训练')
    f.box('source',11,189,53,29,SLATE,['同一张图','低清裁块'],count=False)
    f.box('teacher',97,169,78,29,BLUE,['八主块教师','完整输入，权重冻结'],count=False)
    f.box('features',190,169,76,29,BLUE,['目标特征','上采样前 30 通道'],count=False)
    f.box('target',281,169,79,29,BLUE,['选取目标','只取遮挡位置'],count=False)
    f.box('mask',97,209,78,29,SLATE,['遮挡 25%','先遮挡，再编码'],count=False)
    f.box('student',190,209,76,29,TEAL,['四主块学生','可见上下文'],count=False)
    f.box('predictor',281,209,79,29,PLUM,['预测器','预测隐藏特征'],count=False)
    f.box('loss',390,189,94,29,GOLD,['余弦损失','对齐同一空间位置'],count=False)
    f.edge('source','teacher',[(64,203.5),(80,203.5),(80,183.5),(97,183.5)])
    f.edge('source','mask',[(80,203.5),(80,223.5),(97,223.5)],junction=True)
    f.connect(['teacher','features','target'],[(97,175),(190,266),(281,360)],183.5)
    f.connect(['mask','student','predictor'],[(97,175),(190,266),(281,360)],223.5)
    f.edge('target','loss',[(360,183.5),(375,183.5),(375,197),(390,197)])
    f.edge('predictor','loss',[(360,223.5),(375,223.5),(375,210),(390,210)])
    f.note('losses',11,250,'两组都用完整低清图预测超分结果，计算重建损失。JEPA 组另加图 B 的遮挡预测损失。',a='start')
    f.panel('c','四主块模型的参数分布',271,f'每个主块 28,665 个参数，四个主块合计占 {trunk/n:.2%}','overview')
    chart=f.node('parameters','','icon')
    chart.set('data-scale','data')
    items=list(zip(['CUST × 4','MEDA × 4','块内卷积 × 4','上采样卷积 × 2','首尾卷积'],d['parts']+[u1+u2,stem+last],[TEAL,BLUE,PLUM,GOLD,SLATE]))
    pos=11
    for i,(label,k,pal) in enumerate(items):
        width=473*k/n
        rect(chart,round(pos,4),277,round(width,4),8,pal[3],r=0)
        pos+=width
        x=[11,104,203,302,406][i]
        rect(chart,x,291.5,6,6,pal[3],r=.7)
        text(chart,x+9,297.4,label,REG,INK,True,'start',outside=True)
        text(chart,x+9,308.5,f'{k:,}   ·   {k/n:.2%}',REG,MUTED,False,'start',outside=True)
    assert abs(pos-484)<1e-8
    f.save()


if __name__=='__main__':draw(trace())
