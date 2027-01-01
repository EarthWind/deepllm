"""A²-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
import subprocess
import sys

from lib import (
    BLUE, BLUE_LL, GREEN, GREEN_LL, INK, LINE, MUTED, ORANGE, ORANGE_LL,
    PANEL, PANEL2, arrow, box, ctext, document, footer, header, line, mix,
    circle, path, poly_arrow, raster, rect, render, text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
import a2_jepa_minimal as demo

NAMES = ["00-cover", "01-excitation", "02-training", "03-ranking", "04-inference", "05-results", "06-diagnostics", "07-controls"]
WHITE = '#FFFFFF'
LIGHT = {BLUE: BLUE_LL, GREEN: GREEN_LL, ORANGE: ORANGE_LL, MUTED: PANEL, INK: WHITE}
P = []


def add(*items):
    P.extend(items)


def begin(i, topic, title, sub):
    add(header(title, sub, i, f'{i:02d}  ·  {topic}'))


def node(x, y, w, h, s, col=BLUE, size=16, sub=None):
    return box(x, y, w, h, s, size, LIGHT[col], col, 1.5, 8,
               color=col, weight=700, sub=sub, sub_size=13)


def note(x, y, w, s, col=BLUE, h=48, size=15):
    return box(x, y, w, h, s, size, LIGHT[col], mix(WHITE, col, .19),
               1, 7, color=INK, weight=500)


def table(x, y, widths, rows, rh=38, size=15, highlight=-1):
    for i, row in enumerate(rows):
        yy = y + i * rh
        if i in (0, highlight):
            add(rect(x, yy, sum(widths), rh, PANEL2 if not i else BLUE_LL, 'none', 0, 3))
        else:
            add(line(x, yy+rh, x+sum(widths), yy+rh, LINE, .8))
        for j, (w, val) in enumerate(zip(widths, row)):
            xx = x + sum(widths[:j])
            col = BLUE if i == highlight else MUTED if i == 0 else INK
            add(ctext(xx + (10 if j == 0 else w/2), yy+rh/2, str(val), size-1 if not i else size,
                      anchor='start' if not j else 'middle', fill=col,
                      weight=700 if i in (0, highlight) or not j else 500))


def panel(x,y,w,h,title,sub=''):
    add(rect(x,y,w,h,WHITE,LINE,1.4,12),text(x+24,y+39,title,21,INK,700))
    if sub:
        add(text(x+24,y+73,sub,17,MUTED))


def takeaway(y, items, bottom=842):
    w=(1480-18*(len(items)-1))/len(items)
    for i,(head,main,desc) in enumerate(items):
        x=60+i*(w+18)
        col=[BLUE,GREEN,ORANGE,BLUE][i]
        add(rect(x,y,w,bottom-y,PANEL,LINE,1.3,10),rect(x,y,5,bottom-y,col,'none',0,2),
            text(x+22,y+37,head,18,col,700),text(x+22,y+87,main,23,INK,700),
            text(x+22,y+128,desc,17,MUTED,lh=1.65))


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


def metric(x, y, w, label, value, color, size=22):
    add(text(x,y,label,17,MUTED,600),text(x+w,y,value,size,color,750,anchor='end'))


def drawer(x, y, distance, color):
    """Side view with a cabinet and an extensible drawer."""
    add(rect(x, y, 109, 102, PANEL2, LINE, 2, 5),
        rect(x+11, y+14, 86, 70, WHITE, LINE, 2, 4),
        rect(x+14+distance, y+20, 87, 57, LIGHT[color], color, 2.5, 4),
        rect(x+95+distance, y+13, 9, 72, color, color, 1, 2),
        rect(x+104+distance, y+41, 12, 13, color, color, 1, 3),
        line(x-6, y+103, x+195, y+103, LINE, 2))


def bars(x, y, span, items, step=58, offset=152):
    for i, (label, val, col) in enumerate(items):
        cy = y + i*step
        a = x+offset
        w = span*val/100
        add(ctext(x,cy,label,18,anchor='start',weight=600),
            rect(a,cy-11,span,22,PANEL2,'none',0,3),
            rect(a,cy-11,w,22,col,'none',0,3),
            ctext(a+w+10,cy,f'{val:.1f}%',18,fill=col,weight=700,anchor='start'))


def cover():
    add(text(60,78,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,157,'A²-JEPA',63,INK,800),
        text(60,208,['From Continuation to Consequences,','Learning Action Dynamics in JEPA World Models'],24,INK,700,lh=1.48),
        text(60,297,'只看过开抽屉，机器人怎么学会关抽屉？',25,INK,700),
        text(60,332,'Jin Li、Yijun Shen 等   ·   清华大学、北京智源人工智能研究院、Tensorwell   ·   2026.12',15,MUTED),
        rect(60,362,695,170,PANEL,LINE,1.3,12),text(84,403,'一句话',18,BLUE,700),
        text(84,445,['采集时扰动专家指令，记录实际执行的动作。','训练时从两帧观测反推出中间的动作，让编码器','留住动作造成的变化。测试时仍用原来的规划器。'],20,INK,500,lh=1.56),
        text(60,580,'目录',18,MUTED,700))
    for j,s in enumerate(['执行动作与专家指令','正向预测与反向推断','条件方差与候选排序','为什么两项损失会打平','七项任务的四组对照','方向、幅度与表征诊断','换标签和换模型']):
        add(text(60+345*(j%2),619+34*(j//2),f'{j+1:02d}   {s}',18,INK,500))
    panel(780,60,760,676,'专家只演示拉开，目标图却要求合上','上图为抽屉侧视示意。下图为七项任务的换目标平均成功率，见表 2。')
    for i,(s,d,c) in enumerate([('继续拉开',80,ORANGE),('同一起点',45,BLUE),('推回目标',0,GREEN)]):
        x=826+247*i
        drawer(x,207,d,c)
        add(ctext(x+80,352,s,20,fill=c,weight=700))
    add(arrow(1065,255,1034,255,ORANGE,3),arrow(1250,255,1307,255,GREEN,3),
        line(812,388,1508,388,LINE,1.4))
    bars(818,440,410,list(zip(['专家示范','专家示范 + IDM','动作激励','动作激励 + IDM'],demo.MEANS,[MUTED,MUTED,BLUE,GREEN])),60,185)
    add(note(815,662,688,'IDM 表示逆动力学。两项改动合用，换目标成功率提高 48.0 个百分点。',GREEN,50,17))
    for j,(k,v) in enumerate([('23.9% → 71.9%','换目标  ·  七项任务平均'),('42.4% → 84.2%','原目标  ·  七项任务平均'),('3,000 回合','每项任务每组的示范预算'),('5 个种子','主实验每组的训练次数')]):
        x=60+j*375
        add(rect(x,752,355,94,PANEL,LINE,1.4,9),text(x+19,794,k,26,BLUE,700),text(x+19,826,v,16,MUTED))


def excitation():
    begin(1,'采集  ·  式 4，表 1','同一句专家指令，为什么要记下两个不同的执行值？','单坐标教学例。专家指令为 0.8，该坐标的专家标准差为 0.2。抽到的标准正态样本分别取 +1 和 −1。')
    panel(60,178,855,462,'① 先加噪声，再裁剪，最后执行','噪声标准差取 1.5 × 0.2 = 0.3。下一步专家会看到执行后的新状态。')
    for j,(label,raw,actual) in enumerate([('加 0.3','1.1','1.0'),('减 0.3','0.5','0.5')]):
        chain(90,302+j*116,['专家 0.8',label,raw,'执行 '+actual],[145,146,118,179],[BLUE,ORANGE,MUTED,GREEN],66,66)
        add(ctext(649,285+j*116,'裁剪',15,fill=MUTED))
    add(note(90,536,790,'记录两列　expert_action 保存原指令 0.8，action 保存实际值 1.0 或 0.5。',GREEN,68,18))
    panel(935,178,605,462,'② 一个动作块跨五个环境步','训练按五步取一帧。以抽屉的三个控制量为例。')
    for i in range(6):
        x=984+100*i
        if i<5:
            add(arrow(x+14,373,x+84,373,BLUE,2.3),ctext(x+50,346,f'a{i}',17,fill=BLUE))
        add(circle(x,373,9,WHITE,GREEN if i in (0,5) else MUTED,3),ctext(x,407,f'{i}',16))
    add(ctext(985,307,'起点图像',17,fill=GREEN,weight=700),ctext(1483,307,'终点图像',17,fill=GREEN,weight=700),
        node(968,451,540,61,'A0 = [a0, a1, a2, a3, a4]　共 5 × 3 = 15 维',BLUE,19),
        note(968,537,540,'第 5 步开始执行的动作属于下一块。',ORANGE,67,18))
    takeaway(659,[('每步重新问专家','偏离后还有纠正机会','从当前状态继续完成原任务，无须回到同一状态。'),
                   ('记录动作','把真正引起变化的动作写进去','给旧录像的标签加噪声，画面本身不会变化。'),
                   ('每项任务的预算','3,000 个回合，起点匹配','通常每回合 100 步，抓放和箱中抓取为 150 步。')])


def training():
    begin(2,'训练与规划  ·  图 2，式 1、2、5','同一对观测，正着猜变化，反着猜动作','真实图像经共享编码器得到 Z。蓝色为正向预测，绿色为逆动力学监督，橙色为动作。')
    panel(60,178,936,460,'① 两条训练路径，共用一个编码器','下一帧的真实编码既是前向监督目标，也是逆动力学头的输入。')
    chain(90,287,['历史 X + 动作 A','因果预测器 P','预测下一帧编码','对照真实 Z_{t+1}'],[187,167,186,179],[ORANGE,BLUE,BLUE,BLUE],49,72)
    chain(90,419,['真实 Z_{t} 和 Z_{t+1}','逆动力学头 h','推断动作块','对照执行值 A'],[187,167,186,179],[GREEN,GREEN,GREEN,ORANGE],49,72)
    add(note(90,537,870,'若将预测编码送给 h，预测器可直接传递输入动作，绕开真实的画面变化。',ORANGE,64,18))
    panel(1016,178,524,460,'② 训练配置  ·  LeWM','主实验四组共享骨干和预算。')
    table(1041,273,[185,289],[('项目','设置'),('图像编码器','ViT-tiny，224 × 224'),('预测器','6 层，历史 3 帧'),('SIGReg 权重','0.09'),('IDM 头','3 层，隐藏宽度 256'),('IDM 权重','启用时取 30'),('训练','20 轮，批大小 128')],46,17)
    takeaway(657,[('训练','预测误差 + 正则 + 逆向误差','SIGReg 约束分布，IDM 鼓励保留动作信息。'),
                   ('测试','去掉 IDM，保留编码器和预测器','CEM 每轮采样 300 条候选，保留 30 条精英。'),
                   ('时间单位','5 个动作块覆盖 25 个环境步','主设置每 5 块重新规划，最多执行 50 步。')])


def ranking():
    begin(3,'动作比较  ·  命题 3.1，§6.1','训练误差同为零，为什么两个模型会选相反的动作？','一维教学例，单位已抽象化。真实终点等于动作 a，目标为 −1。专家只做 +1，故训练均值为 +1。')
    panel(60,178,805,461,'① 训练只检查两条线的交点','绿色预测 a。橙色预测 2 − a。虚线标记关抽屉的候选动作 −1。')
    X=lambda a: 415+220*a
    Y=lambda z: 492-63*z
    for z in (-1,0,1,2,3):
        add(line(159,Y(z),699,Y(z),LINE,1),ctext(132,Y(z),str(z),16,fill=MUTED))
    for a in (-1,0,1):
        add(line(X(a),288,X(a),568,MUTED if a else LINE,1,'5 6'),
            ctext(X(a),590,f'{a:+d}' if a else '0',17,fill=MUTED))
    add(text(724,595,'动作 a',17,MUTED),text(85,284,'终点',16,MUTED))
    for b,col in [(0,GREEN),(-2,ORANGE)]:
        lo,hi=demo.plan(b)[0]
        add(line(X(-1),Y(lo),X(1),Y(hi),col,4),circle(X(-1),Y(lo),6,col,col))
    add(circle(X(1),Y(1),7,BLUE,WHITE,2),text(660,434,'专家样本',16,BLUE,700),
        text(213,297,'预测 3',17,ORANGE,700),text(213,563,'预测 −1',17,GREEN,700))
    panel(885,178,655,461,'② 把两个终点分别与目标比较','代价等于预测终点到 −1 的距离平方，选小的那一个。')
    table(914,284,[166,163,163,102],[('预测规则','关的代价','开的代价','选择'),('a','0','4','关'),('2 − a','16','4','开')],58,18,1)
    add(note(915,489,594,'两条线都过 (+1, +1)，专家数据分不出好坏。',BLUE,51,17),
        note(915,556,594,'橙线连变化幅度都猜对了，方向却完全相反。',ORANGE,51,17))
    takeaway(658,[('条件方差 q','固定历史后，动作还剩多少变化','专家动作完全由历史确定时，q = 0。'),
                   ('前向超额风险','橙线斜率相差 −2，代价增加 4q','保持动作均值为 +1，增大方差会惩罚这条错线。'),
                   ('适用范围','固定编码器，比较这一族预测器','训练损失能约束动作效应，不保证规划一定成功。')])


def inference():
    begin(4,'编码器的选择  ·  命题 3.2，例 6.1','当正向损失打平，哪一个编码器会留下动作信息？','线性高斯教学例。响应系数和噪声标准差都取 1，误差按坐标求和。两种编码的单帧分布相同。')
    panel(60,178,779,462,'① 丢掉动作响应，多付多少逆向误差？','横轴为动作创新的方差 q。绿线为能从画面多读出的动作方差。')
    X=lambda q: 156+570*q
    Y=lambda d: 567-500*d
    for z in (0,.1,.2,.3,.4,.5):
        add(line(156,Y(z),746,Y(z),LINE,1),ctext(119,Y(z),f'{z:.1f}',16,fill=MUTED))
    for q in (0,.25,.5,.75,1):
        add(ctext(X(q),595,f'{q:g}',16,fill=MUTED))
    pts=[]
    for i in range(101):
        q=i/100
        delta=demo.risks(q,0)[1]-demo.risks(q,1)[1]
        pts.append(f'{X(q):.2f},{Y(delta):.2f}')
    add(path('M'+' L'.join(pts),GREEN,4),circle(X(1),Y(.5),6,GREEN,GREEN),
        text(744,321,'0.5',17,GREEN,700),text(760,601,'q',18,MUTED),
        circle(X(.25),Y(.05),6,GREEN,GREEN),text(266,524,'0.05',17,GREEN,700),
        note(160,321,300,'差值 = q² / (1 + q)',GREEN,64,21))
    panel(859,178,681,462,'② 取 q = 1，按同一套题打分','两种编码都保留上下文，只有右列保留即时动作响应。')
    table(886,285,[230,196,197],[('误差或分布','舍弃响应','保留响应'),('前向最优误差','1.5','1.5'),('单帧分布','标准高斯','标准高斯'),('逆向最优误差','1.0','0.5')],56,19,3)
    add(note(888,537,620,'加入权重 λ 后，舍弃响应的总目标高出 0.5 × λ。',GREEN,66,18))
    takeaway(658,[('当 q = 0','历史已透露该方向的动作','即使丢掉响应，反推动作也不会多扣分。'),
                   ('当 q = 0.25','前向同为 1.8，逆向相差 0.05','逆向误差从 0.25 降到 0.20。'),
                   ('读图边界','曲线来自例 6.1 的精确解','一般条件下命题 3.2 给出上下界，非成功率曲线。')])


def results():
    begin(5,'结果  ·  表 2','只加逆动力学几乎没变，换一批动作后却多了 26.5 个百分点','Meta-World 换目标成功率（%）。每项任务平均两种换目标测试，主表使用 5 个训练种子。')
    panel(60,178,858,461,'① 七项任务，四组训练','激励指采集时改变并执行动作。IDM 指训练时反推动作。')
    rows=[('任务','专家','专家 + IDM','激励','激励 + IDM')]
    for i,name in enumerate(demo.TASKS):
        rows.append([name]+[f'{r[i]:.1f}' for r in demo.SHIFTED])
    rows.append(['平均',*demo.MEANS])
    table(86,270,[183,127,177,130,189],rows,39,17,8)
    panel(938,178,602,461,'② 固定数据，单看加 IDM 的影响','两行一组，比较同一批数据上的成功率。')
    bars(966,305,329,[('专家',23.9,MUTED),('专家 + IDM',23.6,MUTED),('激励',45.4,BLUE),('激励 + IDM',71.9,GREEN)],56,140)
    add(note(966,522,544,'专家数据 −0.3 点　｜　激励数据 +26.5 点',BLUE,70,19))
    takeaway(658,[('只看均值会漏掉什么','单用激励，推窗和门锁变差','推窗从 22.4% 降到 18.3%，门锁从 20.9% 降到 14.4%。'),
                   ('换目标','只动机械手，或让物体反向运动','两种都要同时满足机械手和物体的位置要求。'),
                   ('原目标','平均成功率从 42.4% 升至 84.2%','箱中抓取是例外，激励 77.9%，合用 76.3%。')])


def diagnostics():
    begin(6,'诊断  ·  图 3–5','动作变了，模型能不能猜对变化的方向？','左侧用等长向量说明方向错误。右侧冻结编码器，分别检查线性可读性和重训预测器后的表现。')
    panel(60,178,663,462,'① 两条轨迹的终点之差','从同一起点分别执行两串动作，比较真实与预测的位移。')
    add(arrow(201,474,201,303,ORANGE,4),arrow(201,474,372,474,GREEN,4),
        circle(201,474,6,INK,INK),text(225,315,'预测差',18,ORANGE,700),
        text(328,507,'真实差',18,GREEN,700),path('M201 446 H229 V474',MUTED,2),
        text(441,366,['幅度比 = 1','方向余弦 = 0'],23,BLUE,700,lh=1.9),
        text(440,464,'等长，方向差 90°',18,MUTED),
        note(86,539,610,'教学示意。两者都来自终点编码之差，不是机械手坐标。',BLUE,62,17))
    panel(743,178,797,462,'② 推窗与门锁  ·  冻结表征后做两种测试','每格依次为仅激励 → 激励加 IDM。前两行是线性探针，最后一行是换目标成功率。')
    table(769,292,[288,228,228],[('检查项','Window','Door-lock'),('机械手位置 R²','0.02 → 0.98','0.01 → 0.97'),('执行动作 R²','0.00 → 0.58','0.00 → 0.54'),('重训预测器后（%）','18.2 → 75.9','15.5 → 55.2')],54,18,3)
    add(note(769,539,744,'只重训预测器也保留了大部分收益，说明编码器学到的信息很关键。',GREEN,62,18))
    takeaway(657,[('专家示范','幅度比接近 1，方向余弦接近 0','候选终点能分开，方向却可能与真实效果无关。'),
                   ('只加激励','推窗和门锁幅度比仅 0.18、0.14','换动作时预测终点挤在一起，难以比较。'),
                   ('另一个诊断','32 选 1，随机命中率约 3.1%','选中最佳候选的频率与 50 步任务成功率不同。')])


def controls():
    begin(7,'控制实验  ·  图 6–7，表 3','保留同一批轨迹，只换动作标签，收益还在吗？','左侧看同一批扰动轨迹应配什么动作。右侧更换世界模型。均为换目标成功率（%），两组实验单独读数。')
    panel(60,178,720,461,'① 固定轨迹，改变监督标签  ·  图 6a','DART 式重标注用原指令替代执行值。')
    table(87,276,[312,172,179],[('训练设置','Push','Drawer'),('原始专家示范','22.2','25.7'),('重标为专家指令','22.3','19.7'),('重标为专家指令 + IDM','28.6','21.8'),('保留执行值','59.8','86.2'),('保留执行值 + IDM','84.6','89.2')],43,18,5)
    add(note(87,548,663,'比较第 3、5 行数据，轨迹相同，两组都有 IDM。',GREEN,57,17))
    panel(800,178,740,461,'② 换模型，再换数据  ·  表 3 节选','每格依次为专家示范 → 动作激励，保留各自训练目标。')
    table(827,276,[239,221,224],[('世界模型','Push','Drawer'),('State WM','42.2 → 95.4','40.3 → 92.7'),('DreamerV3','25.1 → 61.2','27.6 → 76.1'),('DINO-WM','71.3 → 88.0','59.0 → 85.3'),('PLDM','34.1 → 28.5','38.3 → 41.9'),('PLDM + IDM','39.4 → 47.7','24.7 → 53.8')],43,18,1)
    add(note(827,548,684,'直接读状态也有提升。PLDM 在 Push 上单加激励反而下降。',ORANGE,57,17))
    takeaway(657,[('样本量  ·  图 7a','750 段扰动示范胜过 6,000 段专家示范','结论限于 Push、Drawer 的换目标测试。'),
                   ('读表口径','图 6a 与表 2 来自不同实验','主表 5 个种子，辅助对照 3 个。勿跨表相减。'),
                   ('适用范围','七项任务都来自仿真','执行前需要可查询的专家，离线改标签无法替代。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    add(rect(635,314,242,183,WHITE,navy,15,14),
        rect(678,362,203,96,'#dbeafe',navy,10,8),
        rect(868,341,23,137,navy,navy,1,5),
        rect(891,396,30,26,navy,navy,1,4),
        path('M820 400 H754 V377 L712 410 L754 443 V420 H820 Z',GREEN,1,GREEN),
        ctext(768,586,'A²-JEPA',83,fill=navy,weight=800))
    art = document(''.join(P),1536,1024)
    svg=dest/'cover.svg'
    svg.write_text(art,encoding='utf-8')
    if '--svg-only' not in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            png=str(Path(tmp)/'cover.png')
            raster(str(svg),png,1536,1024)
            crop=Path.home()/'.codex/skills/wechat-article/scripts/make_cover.py'
            subprocess.run([sys.executable,str(crop),png,str(dest.parent)],check=True)


def preview():
    from PIL import Image
    dest = Path(__file__).resolve().parents[1]
    sheet = Image.new("RGB", (1932, 2196), "#CBD5E1")
    for i, name in enumerate(NAMES):
        with Image.open(dest / f"{name}.png") as im:
            sheet.paste(im.resize((960, 540), Image.Resampling.LANCZOS),
                        (972 * (i % 2), 552 * (i // 2)))
    sheet.save(dest / "preview.png")


if __name__ == '__main__':
    for i,draw in enumerate([cover,excitation,training,ranking,inference,results,diagnostics,controls]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
