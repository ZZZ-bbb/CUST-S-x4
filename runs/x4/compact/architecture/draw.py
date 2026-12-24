"""Render the slide-independent editable architecture diagrams from trace.json.

Use Python 3.11+ and only the standard library. Run tools/x4_compact_architecture.py
beforehand to remeasure the released checkpoint if it has changed.
"""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent
D = json.loads((ROOT / "trace.json").read_text(encoding="utf-8"))
N = D["parameters"]
STEM, TRUNK, U1, U2, LAST = [D["modules"][k] for k in ("to_feat", "feats", "upconv1", "upconv2", "last_conv")]
CU, ME = [sum(D["block_units"][k].values()) for k in ("cust", "meda")]
CONV = D["block_parameters"] - CU - ME
assert (N, TRUNK, CU, ME, CONV) == (296013, 229320, 9090, 11445, 8130)
assert D["verified_rgb_sum_and_consistency"]
TRACE = D["forward_hooks"]
WIDTH = 495
INK, LINE, MUTED, MIST = "#122b41", "#365068", "#415970", "#d3dfe6"
WHITE = "#ffffff"
# background / outline / text / chart
SLATE = ("#eff3f6", "#8da3b3", "#263e54", "#748493")
TEAL = ("#e0f5f0", "#5ba89a", "#08685c", "#218a79")
BLUE = ("#e8f0ff", "#81a6da", "#214f91", "#467dce")
GOLD = ("#fff0d7", "#d7a154", "#874710", "#e4a146")
PLUM = ("#f0eafb", "#a896cd", "#5b438c", "#8672b1")
ICE = ("#e9f6fc", "#7db6cd", "#205872", "#358cae")
BLK = ("#173f55", "#173f55", "#ffffff", "#173f55")
FONT = "Arimo, 'Source Han Sans CN', 'Noto Sans SC', 'Microsoft YaHei', sans-serif"
REG, HEAD, BIG = 7.1, 8.6, 13.1


def el(root, tag, **attrs):
    return ET.SubElement(root, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

def text(p, x, y, value, size=REG, color=INK, bold=False, a="middle", outside=False):
    tag = el(p, "text", x=x, y=y, fill=color, font_size=size,
             font_weight=700 if bold else 400, text_anchor=a)
    if outside:
        tag.set("data-label", "outside")
    tag.text = value

def rect(p, x, y, w, h, bg, stroke="none", sw=0.65, r=2.8, **attrs):
    return el(p, "rect", x=x, y=y, width=w, height=h, fill=bg, stroke=stroke, stroke_width=sw, rx=r, **attrs)

def line(p, pts, color=LINE, sw=0.85, arrow=False):
    attrs = dict(d="M" + " L".join(f"{x},{y}" for x, y in pts), stroke=color,
                 stroke_width=sw, fill="none", stroke_linejoin="round")
    if arrow:
        attrs["marker_end"] = "url(#tip)"
    return el(p, "path", **attrs)

def shape(v):
    return "×".join(map(str, v[1:]))

def dot(g, x, y, color=LINE):
    el(g, "circle", cx=x, cy=y, r=1.45, fill=color)


class Fig:
    def __init__(self, folder, title, right, caption, height=317):
        self.folder = ROOT / folder
        self.folder.mkdir(exist_ok=True)
        self.spec = dict(meta=dict(
            id="cust-" + folder, title=title, system=dict(name="CUST-296K ×4", one_liner=caption),
            family="ai", venue="cvpr", kind="architecture", figure_kind="whole-system" if folder=="overview" else "subsystem",
            column="double", width_pt=WIDTH, max_height_pt=height, template="ai", direction="left-right",
            palette="custom", font="arial", step_markers="none", language="zh", version=1,
            ai=dict(kinds=["model-anatomy", "stage-pipeline"], subfield="vision", arrangement="panels-column",
                    grouping=["framed-boxes", "whitespace"], samples="none", idioms=["skip-connection", "cnn-stack"],
                    materials=["compact_x4.pt", "trace.json"]), caption_draft=caption),
            style_overrides=dict(palette_roles=dict(module=TEAL[0], stroke=LINE, text=INK)),
            panels=[], nodes=[], edges=[], annotations=[], legend=dict(mode="none"))
        self.svg = ET.Element("svg", {"xmlns":"http://www.w3.org/2000/svg", "width":f"{WIDTH}pt",
                              "height":f"{height}pt", "viewBox":f"0 0 {WIDTH} {height}",
                              "font-family":FONT, "font-size":str(REG), "role":"img", "aria-labelledby":"title description"})
        el(self.svg, "title", id="title").text = title
        el(self.svg, "desc", id="description").text = caption
        marker = el(el(self.svg, "defs"), "marker", id="tip", markerUnits="userSpaceOnUse",
                    markerWidth=3.9, markerHeight=3.9, refX=3.8, refY=1.95, orient="auto", viewBox="0 0 3.9 3.9")
        el(marker, "path", d="M0,0 L3.9,1.95 L0,3.9 Z", fill=LINE)
        rect(self.svg, 0, 0, WIDTH, height, WHITE, r=0)
        self.p = self.svg
        self.note("name", 11, 20, title, BIG, INK, True, "start", "title")
        self.note("meta", 484, 19.3, right, HEAD, TEAL[2], True, "end")
        line(self.svg, [(11, 28), (484, 28)], INK, 0.95)

    def note(self, i, x, y, value, size=REG, color=MUTED, bold=False, a="middle", kind="label"):
        self.spec["annotations"].append(dict(id=i, text=value, kind=kind))
        g = el(self.p, "g", id="a:"+i, data_kind="annotation")
        text(g, x, y, value, size, color, bold, a)
        return g

    def panel(self, i, label, y, right="", axis="stages"):
        self.panel_id = i
        self.spec["panels"].append(dict(id=i, label=label, panel_label=i.upper(), axis=axis, order=len(self.spec["panels"])))
        self.p = el(self.svg, "g", id="p:"+i, data_kind="panel")
        if i != "a":
            line(self.p, [(11, y-13), (484, y-13)], MIST, 0.65)
        text(self.p, 11, y, i.upper(), HEAD, TEAL[2], True, "start")
        text(self.p, 23, y, label, HEAD, INK, True, "start")
        if right:
            text(self.p, 484, y-0.2, right, REG, MUTED, False, "end")

    def node(self, i, label, kind="module", role="existing"):
        nodes = self.spec["nodes"]
        nodes.append(dict(id=i, label=label, kind=kind, panel=self.panel_id, role=role, order=len(nodes)))
        return el(self.p, "g", id="n:"+i, data_kind="node", data_role=role, data_panel=self.panel_id)

    def edge(self, a, b, pts, name=None, junction=False):
        i = name or f"{a}-{b}"
        self.spec["edges"].append({"id":i, "from":a, "to":b, "kind":"data", "style":"solid"})
        g = el(self.p, "g", id="e:"+i, data_kind="edge", data_from=a, data_to=b, data_edge_kind="data")
        line(g, pts, arrow=True)
        if junction:
            dot(g, *pts[0])
        return g

    def connect(self, ids, bounds, y):
        for i, (a,b) in enumerate(zip(ids, ids[1:])):
            self.edge(a, b, [(bounds[i][1], y), (bounds[i+1][0], y)])

    def add(self, i, x, y, r=5.3):
        g = self.node(i, "", "icon")
        el(g, "circle", cx=x, cy=y, r=r, fill=WHITE, stroke=LINE, stroke_width=0.85)
        for dx,dy in ((2.8,0),(0,2.8)):
            line(g, [(x-dx,y-dy),(x+dx,y+dy)], LINE, 0.95)

    def box(self, i, x, y, w, h, pal, lines, gap=10.7, title=HEAD, count=True):
        g = self.node(i, " ".join(lines[:2]) if lines[0] in ("3×3 卷积","线性层") else lines[0])
        rect(g, x, y, w, h, pal[0], pal[1])
        base = y + (h - (len(lines) - 1)*gap)/2 + 2.55
        for j, val in enumerate(lines):
            highlight = j==0 or (j==len(lines)-1 and count)
            text(g, x+w/2, round(base+j*gap, 2), val, title if j==0 else REG,
                 pal[2] if highlight else INK, highlight)
        return g

    def port(self, i, x, y, name, label):
        g = self.node(i, name, "port")
        text(g, x, y-2.4, name, HEAD, INK, True)
        text(g, x, y+8.5, label, REG, MUTED)

    def rgb(self, i, cx, y, label, w):
        g = self.node(i, label, "icon")
        h = w*9/16
        for j, (bg, stroke) in enumerate([("#ffd3c5", "#be6c57"), ("#a5e3cb", "#35836c"), ("#b7d9fe","#427aa4")]):
            rect(g, cx-w/2+2.35*(j-1), y-h/2+2.35*(j-1), w, h, bg, stroke, sw=0.6, r=0.6)
        text(g, cx, 108, label, REG, INK, True, outside=True)

    def save(self):
        self.spec["meta"]["panels"] = len(self.spec["panels"])
        ET.indent(self.svg, "  ")
        (self.folder/"fig.svg").write_text(ET.tostring(self.svg, encoding="unicode")+"\n", encoding="utf-8")
        (self.folder/"spec.json").write_text(json.dumps(self.spec, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


def overview():
    f = Fig("overview", "CUST-296K ×4   整网结构", f"{N:,} 个参数    /    FP32 权重 {D['fp32_bytes']/2**20:.2f} MiB",
            "部署网络先在原始分辨率执行 8 个独立主块，再用两次像素重排放大到 4 倍。RGB 残差与双线性基底相加后做一次限幅回投。")
    f.panel("a", "从输入到重建", 42, "框内末行为参数量    /    尺寸为通道 × 高 × 宽，省略批次")
    y = 87
    f.rgb("lr", 25.5, 82, "LR 输入", 19)
    f.box("stem", 52, 64, 45, 46, SLATE, ["3×3 卷积", "3 → 30", f"{STEM:,}"], gap=12)
    main = f.node("trunk", "主块 × 8")
    rect(main, 111, 64, 56, 46, TEAL[0], TEAL[1])
    text(main, 139, 76, "主块 × 8", HEAD, TEAL[2], True)
    for j in range(8):
        rect(main, 117.25 + j*5.55, 82, 4.5, 10, TEAL[3], r=0.7)
    text(main, 139, 102, f"{TRUNK:,}", REG, TEAL[2], True)
    f.add("feat-sum", 180, y)
    for j, (x, n) in enumerate(((193,U1), (255,U2)), 1):
        f.box("up"+str(j), x, 64, 53, 46, GOLD, [f"上采样 {j}", "30 → 120", "PS ×2 → 30", f"{n:,}"], gap=10.3)
    f.box("head", 315.5, 64, 41, 46, SLATE, ["3×3 卷积", "30 → 3", f"{LAST:,}"], gap=12)
    f.add("rgb-sum", 367, y)
    f.box("correct", 379, 64, 47, 46, ICE, ["一致性校正", "限幅回投", "0 参数"], gap=12, title=REG)
    f.rgb("sr", 459, 82, "SR 输出", 34)
    f.connect(["lr","stem","trunk","feat-sum","up1","up2","head","rgb-sum","correct","sr"],
              [(10,37.35),(52,97),(111,167),(174.7,185.3),(193,246),(255,308),(315.5,356.5),(361.7,372.3),(379,426),(439.65,478)], y)
    f.edge("stem","feat-sum",[(104,y),(104,55),(180,55),(180,60),(180,81.7)], junction=True)
    f.note("long-skip",142,52,"浅层特征直连")
    f.edge("lr","rgb-sum",[(46,y),(46,132),(367,132),(367,92.3)],junction=True)
    f.edge("lr","correct",[(46,132),(46,146),(402.5,146),(402.5,110)],junction=True)
    f.note("bilinear",205,129,"原图经双线性插值放大 4 倍")
    f.note("consistency",220,143,"原图作为回投校正的参照")
    shapes = [D["input_shape"],TRACE["to_feat"][0],TRACE["feats"][0],*TRACE["pixel_shuffle"],TRACE["last_conv"][0],D["output_shape"]]
    for k, (cx, sz) in enumerate(zip((25.5,74.5,139,219.5,281.5,336,459),shapes)):
        f.note(f"shape{k}",cx,120.3,shape(sz),color=INK)
    f.note("ops",11,158,"每级上采样依次执行 3×3 卷积、像素重排（PS ×2）和 LeakyReLU。圆圈中的加号表示逐元素相加。",a="start")
    f.panel("b", "单个主块", 179, f"每块 {D['block_parameters']:,} 个参数，8 块权重相互独立", "zoom")
    y = 213
    f.port("in", 27, y, "输入", "30 通道")
    f.box("cust", 61, 194, 107, 38, TEAL, ["CUST 聚类注意力模块", "Q、K 为 29 维，V 为 30 维", f"{CU:,}"])
    f.box("meda", 182, 194, 109, 38, BLUE, ["MEDA 窗口注意力模块", "Q、K、V 均为 24 维", f"{ME:,}"])
    f.box("mix", 305, 194, 84, 38, PLUM, ["3×3 卷积", "30 → 30", f"{CONV:,}"])
    f.add("block-sum", 410, y)
    f.port("out", 461, y, "输出", "30 通道")
    f.connect(["in","cust","meda","mix","block-sum","out"],
              [(14,39),(61,168),(182,291),(305,389),(404.7,415.3),(447,479)], y)
    f.edge("in","block-sum",[(50,y),(50,187),(410,187),(410,207.7)],junction=True)
    f.panel("c", "全网参数分布", 254, f"8 个主块共 {TRUNK:,} 个参数，占 {TRUNK/N:.2%}", "overview")
    chart = f.node("distribution","","icon")
    chart.set("data-scale","data")
    parts = [("CUST × 8",CU*8,TEAL),("MEDA × 8",ME*8,BLUE),("块内卷积 × 8",CONV*8,PLUM),
             ("上采样卷积 × 2",U1+U2,GOLD),("首尾卷积",STEM+LAST,SLATE)]
    assert sum(b for _,b,_ in parts) == N
    x = 11
    for i,(label,n,pal) in enumerate(parts):
        w = 473*n/N
        rect(chart,round(x,4),263,round(w,4),11,pal[3],r=0)
        x+=w
        x0 = (11,104,203,302,406)[i]
        rect(chart,x0,283.1,6,6,pal[3],r=0.9)
        text(chart,x0+9,288.8,label,REG,INK,True,"start",outside=True)
        text(chart,x0+9,301.3,f"{n:,}   ·   {n/N:.2%}",REG,MUTED,False,"start",outside=True)
    f.save()


def detail():
    c, m = D["block_units"]["cust"], D["block_units"]["meda"]
    assert c["ffn"] == m["ffn"] == 5130
    assert D["meda_windows"] == [20,22,24,26]*2
    f = Fig("block", "CUST-296K ×4   主块细节", "9,090 + 11,445 + 8,130 = 28,665 个参数",
            "每个主块依次经过 CUST、MEDA 和一个 3×3 卷积，再加回块输入。CUST 与 MEDA 的前馈网络结构相同，权重独立。")
    f.panel("a", f"CUST 聚类注意力模块  ·  {CU:,}", 42,
            "位置编码 300   +   归一化 60   +   注意力 3,600   +   前馈 5,130")
    y = 76
    f.port("c-in", 24, y, "输入", "30 通道")
    f.box("position", 53, 61, 48, 30, TEAL, ["位置编码", "DW 3×3"], count=False)
    f.add("pos-sum", 113, y)
    f.box("cluster", 127, 61, 55, 30, TEAL, ["LN 与聚类", "8×8 基础窗"], count=False)
    f.box("sort", 193, 61, 58, 30, TEAL, ["按簇排序", "每组 64 个查询"], count=False)
    f.box("masked", 262, 61, 65, 30, TEAL, ["同簇注意力", "Q/K 29，V 30"], count=False)
    f.box("inverse", 337, 61, 51, 30, TEAL, ["门控投影", "还原顺序"], count=False)
    f.add("c-add", 399, y)
    f.box("c-ffn", 413, 61, 26, 30, PLUM, ["前馈", "见 C"], count=False)
    f.add("c-result", 452, y)
    f.port("c-out", 476.5, y, "输出", "30 通道")
    f.connect(["c-in","position","pos-sum","cluster","sort","masked","inverse","c-add","c-ffn","c-result","c-out"],
              [(11,39),(53,101),(107.7,118.3),(127,182),(193,251),(262,327),(337,388),(393.7,404.3),(413,439),(446.7,457.3),(463,489)],y)
    f.edge("c-in","pos-sum",[(44,y),(44,53),(113,53),(113,70.7)],junction=True)
    f.edge("pos-sum","c-add",[(116.75,72.25),(121,68),(121,53),(399,53),(399,70.7)])
    f.edge("c-add","c-result",[(402.75,72.25),(407,68),(407,53),(452,53),(452,70.7)])
    f.note("groups",11,104,"每个 64×64 区域含 8×8 个基础窗。根据像素特征与各窗均值的相似度分簇，再按簇编号排序。",a="start")
    f.note("candidates",11,115,"每组 64 个查询，左右各扩展 16 个位置，最多查看 96 个候选键。掩码仅保留同簇的键。",a="start")
    f.panel("b", f"MEDA 窗口注意力模块  ·  {ME:,}", 137,
            "多尺度增强 1,635   +   注意力 4,680   +   前馈 5,130")
    y = 171
    f.port("m-in",24,y,"输入","30 通道")
    f.box("lth",53,156,55,30,BLUE,["多尺度增强","1/2 与 1/4 尺度"],count=False)
    f.box("project",126,156,56,30,BLUE,["LN 与投影","29 → 78"],count=False)
    f.box("window",193,156,65,30,BLUE,["窗口注意力","Q/K/V 各 24 维"],count=False)
    f.box("expand",269,156,58,30,BLUE,["恢复通道","24 + 6 → 30"],count=False)
    f.box("merge",337,156,51,30,BLUE,["窗口融合","门控投影"],count=False)
    f.add("m-add",399,y)
    f.box("m-ffn",413,156,26,30,PLUM,["前馈","见 C"],count=False)
    f.add("m-result",452,y)
    f.port("m-out",476.5,y,"输出","30 通道")
    f.connect(["m-in","lth","project","window","expand","merge","m-add","m-ffn","m-result","m-out"],
              [(11,39),(53,108),(126,182),(193,258),(269,327),(337,388),(393.7,404.3),(413,439),(446.7,457.3),(463,489)],y)
    f.edge("lth","m-add",[(117,y),(117,148),(399,148),(399,165.7)],junction=True)
    f.edge("m-add","m-result",[(402.75,167.25),(407,163),(407,148),(452,148),(452,165.7)])
    f.note("projection",11,199,"投影的 78 维由位置特征 30 维、K 和 V 各 24 维组成。Q 从位置特征得到，注意力输出补回 6 维后再加入位置编码。",a="start")
    f.note("windows",11,210,"8 个主块的窗口边长依次为 20、22、24、26、20、22、24、26。常规步幅为边长减 2，边缘处按覆盖情况加权。",a="start")
    f.panel("c", "卷积前馈网络  ·  每个 5,130", 233, "每个主块有两个独立的前馈网络，全网共 16 个", "zoom")
    y = 269
    f.port("f-in",24,y,"输入","30 维")
    f.box("norm",52,250,78,38,SLATE,["无仿射参数的 LN","保留前 29 维","0 参数"])
    f.box("fc1",144,250,63,38,PLUM,["线性层","29 → 60","1,800"])
    f.box("gelu",221,250,49,38,SLATE,["GELU","60 维","0 参数"])
    f.box("depth",289,250,66,38,PLUM,["DW 5×5","60 → 60","1,500"])
    f.add("f-sum",370,y)
    f.box("fc2",387,250,62,38,PLUM,["线性层","60 → 30","1,830"])
    f.port("f-out",474,y,"输出","30 维")
    f.connect(["f-in","norm","fc1","gelu","depth","f-sum","fc2","f-out"],
              [(11,36),(52,130),(144,207),(221,270),(289,355),(364.7,375.3),(387,449),(464,484)],y)
    f.edge("gelu","f-sum",[(279,y),(279,243),(370,243),(370,263.7)],junction=True)
    total = 16*c["ffn"]
    f.note("ffn-share",11,304,f"LN 表示层归一化，DW 表示逐通道卷积。16 个前馈网络共 {total:,} 个参数，已计入上方两个模块，占整网的 {total/N:.2%}。",a="start")
    f.save()


if __name__ == "__main__":
    overview()
    detail()
