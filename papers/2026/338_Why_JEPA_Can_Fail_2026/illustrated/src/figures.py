"""Why JEPA Can Fail · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
import subprocess
import sys

from lib import (
    BLUE, BLUE_LL, GREEN, GREEN_LL, INK, LINE, MUTED, ORANGE, ORANGE_LL,
    PANEL, PANEL2, arrow, box, ctext, document, footer, header, line, mix,
    circle, path, raster, rect, render, text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
import why_jepa_can_fail_minimal as demo

NAMES = ["00-cover","01-refresh","02-white","03-sigreg","04-grid","05-readout","06-repair","07-scope"]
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


def cover():
    add(text(60,80,'论文方法图解  ·  共 8 张',18,MUTED,700),
        text(60,155,'JEPA 的全局最优反例',54,INK,800),
        text(60,208,'Why JEPA and LeJEPA Can Fail',32,INK,700),
        text(60,251,'at Every Global Optimum',32,INK,700),
        text(60,304,'Tianhao Chen   ·   PearsEVO   ·   2026.12',18,MUTED),
        rect(60,346,682,186,PANEL,LINE,1.3,12),
        text(85,389,'同一块屏幕，两种预测',19,BLUE,700),
        text(85,434,['屏幕上的背景比号码多保持片刻。允许模型自己','决定预测什么，它可以只记住背景。换成考下一帧','的号码，所有最优编码都只剩随机猜测的水平。'],21,INK,500,lh=1.62),
        text(60,578,'目录',18,MUTED,700))
    for j,s in enumerate(['两枚独立的硬币','白化目标的最优解','有限批次的正则代价','同一损失的准确率网格','读数精度与噪声','如何改变选择','控制、投影与边界']):
        add(text(60+345*(j%2),617+34*(j//2),f'{j+1:02d}   {s}',18,INK,500))
    panel(774,60,766,676,'猜下一帧的号码  ·  原文图 1','百分类构造，同一数据分布。最高可达准确率，越大越好。')
    for j,(label,v,c) in enumerate([('完整输入 X',.99,BLUE),('只记当前号码 D 的标量',.99,GREEN),
                                    ('白化自预测 S 的任意全局最优编码',.01,ORANGE),
                                    ('双视图 LeJEPA 目标 F 的任意全局最优编码',.01,ORANGE)]):
        y=209+j*103
        metric(811,y,651,label,f'{v:.0%}',c,27)
        add(rect(811,y+18,655,24,PANEL2,'none',0,3),rect(811,y+18,v*655,24,c,'none',0,3))
    add(note(808,622,688,'两种最优编码都随背景变化。题目在训练前就已确定。',BLUE,60,18))
    for j,(v,s) in enumerate([('10,000 × 100','背景数 × 号码数'),('98 个百分点','同一任务上的准确率差距'),('990,001 种','足够小的同一正超额下可达的准确率'),('28 页','扩展版  ·  理论反例与解析补充')]):
        x=60+374*j
        add(rect(x,759,358,88,PANEL,LINE,1,10),text(x+16,797,v,25,BLUE,700),text(x+16,829,s,16,MUTED))


def refresh():
    begin(1,'数据过程  ·  §2.1，式 1','背景和号码各掷一次硬币，哪一个更容易预测？','每一步独立决定两个属性是否保留。重抽时按原分布均匀抽样，可能再次抽到原值。')
    panel(60,178,843,462,'① 从当前画面到下一帧','以下只示意一次转移。行与行相互独立，硬币上的概率指保留旧值。')
    for j,(label,rate,n,c) in enumerate([('背景 A','199/200','10,000',BLUE),('号码 D','98/99','100',GREEN)]):
        y=333+162*j
        add(node(90,y,144,70,label,c,20),arrow(243,y+35,284,y+35,c,2.4),
            node(294,y,206,70,'保留概率 '+rate,c,17),
            path(f'M510,{y+35} H560 V{y-4} H606',c,2,arrow=True),
            path(f'M510,{y+35} H560 V{y+78} H606',MUTED,2,arrow=True),
            node(618,y-32,250,56,'保留当前值',c,18),
            node(618,y+50,250,56,'从 '+n+' 种里重抽',MUTED,17))
    panel(923,178,617,462,'② 给定当前号码 37，猜下一帧','最佳做法是继续猜 37。两条路径都能答对。')
    for j,(s,t,c) in enumerate([('直接保留','98 / 99',GREEN),('重抽时恰好又是 37','1 / 99 × 1 / 100',BLUE),('两者相加','99%',GREEN)]):
        metric(958,319+j*70,540,s,t,c)
        add(line(958,338+j*70,1498,338+j*70,LINE))
    add(note(956,527,549,'只知道背景，100 个号码仍然等可能。',ORANGE,65,19))
    takeaway(659,[('观察','当前输入有两种独立属性','10,000 种背景和 100 个号码等概率组合。'),('训练','预测下一帧的编码','同一个函数 f 决定两帧各自的编码。'),('评价','猜下一帧的号码','提前固定任务，允许任何可测的分类器。')])


def white():
    begin(2,'白化标量自预测  ·  引理 1，式 5–7','把编码的方差分成三份，看看谁在下一帧留下最多','均值为零、方差为一。每个编码都重新配上最好的预测器。右边比较的是超出最低损失的部分。')
    panel(60,178,775,462,'① 一张编码表的三个正交分量','当前背景确定行，号码确定列。a、b、i 表示各分量的方差。')
    table(89,290,[166,219,135,195],[['分量','怎样得到','方差','条件期望乘数'],['背景 U','按行求均值','a','α'],['号码 V','按列求均值','b','β'],['交互 I','减掉前两项','i','αβ']],54,18,1)
    add(note(90,546,714,'α > β > αβ     ·     a + b + i = 1     ·     行内变化 h = b + i',GREEN,58,19))
    panel(855,178,685,462,'② 三项代价都不能为负','把只记背景的最小值 1 − α² 从训练损失 S 中减去。')
    for j,(label,v,col) in enumerate([('行内变化的代价','(α² − β²) h',ORANGE),('交互项额外代价','β² (1 − α²) i',BLUE),('只看编码带来的预测损失','e_{f}',GREEN)]):
        y=291+j*74
        add(node(886,y,286,54,label,col,18),ctext(1325,y+27,v,22,fill=col,weight=700))
    add(note(886,546,620,'三项之和为零，必有 h = 0。每一行只能填一个值。',ORANGE,58,18))
    takeaway(659,[('达到下界','最低损失 0.009975','白化的背景编码，配预测器 p(z) = αz。'),('排除其余编码','只要 h > 0，损失就更大','第一项的系数约 0.010125，严格为正。'),('保留了什么','方差仍为 1','不输出常数，也能完全丢掉下一帧号码。')])


def sigreg():
    begin(3,'双视图 LeJEPA  ·  式 3、4、9，附录 A','每行只留一个代表，省下的损失够付正则代价吗？','每个视图按 N = 128 单独计算 SIGReg，再对批次取期望。下图用 17 个频率节点和 λ = 0.05 计算。')
    panel(60,178,700,462,'① 每个背景独立抽一列，随后固定','示意表，深色格为抽中的值。替换后同一行每列相同。')
    for j in range(3):
        y=319+j*75
        k=[1,2,0][j]
        for i in range(3):
            val=3*j+i+1
            on=i==k
            add(rect(96+75*i,y,64,54,BLUE if on else PANEL,BLUE if on else LINE,1,6),
                ctext(128+75*i,y+27,str(val),20,fill=WHITE if on else INK),
                node(498+75*i,y,64,54,str(3*j+k+1),GREEN,20))
        add(arrow(337,y+27,479,y+27,BLUE,2.3))
    add(note(90,558,637,'替换表不再依赖号码，输出的边际分布可能改变。',GREEN,50,17))
    panel(780,178,760,462,'② 替换前后的期望差额  ·  每单位 h','横条长度对应系数，省下的对齐损失减去正则最多增加的代价。')
    w,a,r,g=demo.margins()
    for j,(label,v,c) in enumerate([('对齐收益下界',a,BLUE),('正则代价上界',r,ORANGE),('净收益下界',g,GREEN)]):
        y=310+89*j
        metric(816,y,677,label,f'{v:.7f}',c,21)
        add(rect(816,y+15,670*v/a,19,c,'none',0,3))
    add(note(812,553,692,'按式 9 数值复算。原文用有理数估计严格证明系数 > 1/4000。',BLUE,55,16))
    takeaway(659,[('为什么能替换','只需存在一张更好的表','平均成本严格降低，至少有一次抽取更好。'),('为什么没变常数','平衡的 ±0.1 优于常数零','它仅用于排除常数，未声称它达到最小值。'),('为什么限定设置','代价随背景数 M 增加而下降','换批大小、权重、频率网格都要重算。')])


def levels():
    begin(4,'可达准确率  ·  定理 2，式 10，附录 B','训练损失完全相同，为什么能有 990,001 种准确率？','左边解释计数。右边给出原论文百万状态构造的结论。每张表都是确定的，分类器只观察编码值。')
    panel(60,178,703,462,'① 看见一个编码值，选其中出现最多的号码','教学小表，2 个背景、3 个号码。相同字母表示相同读数。')
    table(95,292,[183,150,150,150],[['背景','号码 0','号码 1','号码 2'],['第一行','甲','甲','乙'],['第二行','丙','丁','丁']],55,18,1)
    add(text(97,504,'甲、乙、丙、丁各能猜对 1 个当前状态，共 4 个。',19,INK,600),
        note(94,545,633,'比每行各猜对 1 个多了 2 个，所以 q = 4 − 2 = 2。',GREEN,58,17))
    panel(784,178,756,462,'② 回到 10,000 × 100 的原始表','正超额 e 固定在定理区间内，q 可以逐个取到以下所有整数。')
    add(node(824,298,672,62,'下一类准确率 = 1% + (98/99) × q / 1,000,000',BLUE,20))
    for j,q in enumerate([0,495000,990000]):
        x=875+j*282
        if j<2:
            add(line(x,439,x+282,439,LINE,5))
        col=[ORANGE,BLUE,GREEN][j]
        add(circle(x,439,9,col,col),ctext(x,403,f'{float(demo.accuracy(q)):.0%}',24,fill=col,weight=700),
            ctext(x,480,f'q = {q:,}',17,fill=MUTED))
    add(note(820,545,676,'从 0 数到 990,000，包含两个端点。图中只标出三项。',BLUE,58,17))
    takeaway(659,[('精确最优','e = 0 时只有 1%','两个目标的全部最优解都只保留背景。'),('白化目标 S','0 < e < α² (1 − β²)','右端点不包含在内，那里无法实现 q = 1。'),('软正则目标 F','任意 e > 0','可达集合不说明训练会选中哪一个。')])


def plots():
    begin(5,'二分类读出  ·  §4.2，按原文图 2 公式重绘','信号缩得很小，精确读数和有噪读数会怎样分开？','这里换成两个独立符号，α = 0.9、β = 0.6。横轴 t 是任务信号的幅度。右侧把背景额外告诉读出器。')
    for j,(title,sub,marks) in enumerate([
            ('① 白化损失的超额','ΔS = 0.45 t²，最优预测器随编码一起调整。',['0','0.0015','0.0030','0.0045']),
            ('② 下一符号的最佳分类准确率','绿色为精确读出，橙色加入标准差 0.04 的高斯噪声。',['50%','60%','70%','80%'])]):
        x=60+750*j
        panel(x,178,730,462,title,sub)
        left=x+119
        for i,s in enumerate(marks):
            y=557-i*80
            add(line(left,y,left+553,y,LINE,1.2),ctext(left-16,y,s,16,anchor='end',fill=MUTED))
        for i,s in enumerate(['0','0.02','0.04','0.06','0.08','0.10']):
            xx=left+110.6*i
            add(ctext(xx,583,s,16,fill=MUTED))
        add(ctext(left+276,614,'任务信号幅度 t',17,fill=MUTED))
        pts=[]
        for i in range(201):
            loss,_,acc,_=demo.binary(i/2000)
            y=557-240*((acc-.5)/.3 if j else loss/.0045)
            pts.append(f'{left+553*i/200:.3f},{y:.3f}')
        add(path('M'+' L'.join(pts),ORANGE if j else BLUE,4))
        if j:
            add(line(left+7,317,left+553,317,GREEN,4),circle(left,317,6,WHITE,GREEN,3),
                circle(left,557,6,GREEN,GREEN),text(left+290,472,'有噪读出  ·  σ = 0.04',17,ORANGE,700))
    takeaway(659,[('精确读出','t = 0 时为 50%','任意足够小的正 t 都能区分两个符号。'),('加入噪声','t = 0.04 时约为 70.48%','已知背景的成绩是隐藏背景时的上界。'),('回到百分类  ·  定理 3','比较噪声 σ 与预算 ε 的平方根','保持噪声为正，收紧预算会逼近随机猜测。')])


def repair():
    begin(6,'改变训练目标  ·  定理 6–7，式 14','给训练加一道固定考题，或者扣掉背景已经能回答的部分','两个不同的充分条件。左侧用三状态教学例说明严格阈值，右侧沿用四状态模型中的保留率。')
    panel(60,178,734,462,'① 固定未来目标 q，让各行条件均值分开','假设 3 个当前状态等可能，未来目标的条件均值分别是 0、2、5。')
    for i,v in enumerate([0,2,5]):
        x=144+107*v
        add(node(x-41,293,82,54,str(v),BLUE,20))
        if i<2:
            add(arrow(x,357,251,423,ORANGE,2.4))
    add(node(186,437,130,54,'共用 1',ORANGE,18),text(356,464,'两项平方误差各为 1',19,INK,600),
        note(91,539,671,'额外均方误差至少为 2/3。严格小于它，三者就不能合并。',GREEN,62,17))
    panel(814,178,726,462,'② 扣掉线索 C 已经解释的预测能力','ρ 是线索与背景的相关性。比较背景分数和任务分数。')
    table(844,293,[120,205,176,161],[['ρ','0.81 (1 − ρ²)','0.36','胜出因子'],['0','0.8100','0.36','背景 A'],['0.6','0.5184','0.36','背景 A'],['0.8','0.2916','0.36','任务 B']],50,18,3)
    add(note(845,539,661,'临界值 |ρ| ≈ 0.745。越过它，背景不再占优。',GREEN,62,18))
    takeaway(659,[('先验要求','转移矩阵没有重复行','才能找到分开全部条件均值的标量目标。'),('误差要求','阈值随最小间距的平方变化','状态多且间距小时，充分条件可能很苛刻。'),('线索要求','先知道一部分背景','更换判据之后，还要考虑初始化和优化。')])


def scope():
    begin(7,'控制与适用范围  ·  定理 9–10，§9，命题 8','动作、投影和骨干特征，哪一层还保留着任务信息？','以下是三个独立论证。动作成功率、平方风险和分类准确率不能直接比较。')
    panel(60,178,733,462,'① LeWM 的一步控制  ·  背景在回合内固定','动作 u 交换号码 u 与目标号码，其余不动。另有随机重抽。')
    for j,(s,a,b,c) in enumerate([('看见当前号码','选择 u = D','99%',GREEN),('只见最优编码','不知 D','1%',ORANGE)]):
        y=310+106*j
        chain(90,y,[s,a,b],[198,190,130],[c,c,c],gap=66,h=62)
    add(note(90,540,671,'训练可以看到动作。执行时仍得知道该交换哪一个号码。',BLUE,58,17))
    panel(812,178,728,462,'② 看见投影 Z，能推断上游特征 H 吗？','取第一坐标作为投影。下面两种骨干特征被打出完全相同的分数。')
    for j,(label,c) in enumerate([('H₁ = ( g(A), B )',GREEN),('H₂ = ( g(A), 0 )',ORANGE)]):
        y=310+106*j
        add(node(844,y,208,62,label,c,19),arrow(1060,y+31,1110,y+31,MUTED,2.2),
            node(1119,y,157,62,'Z = g(A)',BLUE,18),ctext(1396,y+31,['上游保留 B','上游丢失 B'][j],18,fill=c,weight=700))
    add(note(842,540,668,'若投影在骨干特征的取值集合上单射，两层才能相互恢复。',GREEN,58,17))
    takeaway(659,[('SADL  ·  独立四状态例子','两层都可能只传背景','指定矩惩罚，供给惩罚为正，研究前向值。'),('真实网络','分别测试投影前后','跨样本归一化还会改变逐点编码假设。'),('结论边界','反例否定普遍保证','这里没有测量真实视频训练的失败比例。')])
def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    for j,(width,color) in enumerate([(390,navy),(390,navy),(19,ORANGE),(19,ORANGE)]):
        y=307+j*53
        add(rect(573,y,390,34,'#e4ecfa','none',0,7),rect(573,y,width,34,color,'none',0,7))
    add(ctext(768,581,'JEPA',92,fill=navy,weight=800))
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
    for i,draw in enumerate([cover,refresh,white,sigreg,levels,plots,repair,scope]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
