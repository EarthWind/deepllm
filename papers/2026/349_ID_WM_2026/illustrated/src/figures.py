"""ID-WM · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
import subprocess
import sys

from lib import (
    BLUE, BLUE_LL, GREEN, GREEN_LL, INK, LINE, MUTED, ORANGE, ORANGE_LL,
    PANEL, PANEL2, arrow, box, ctext, document, footer, header, line, mix,
    circle, path, poly_arrow, raster, rect, render, text,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
import id_wm_minimal as demo

NAMES = ["00-cover", "01-hierarchy", "02-diffusion", "03-search", "04-control", "05-results", "06-horizon", "07-vision"]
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


def door(x, y, w, h, compact=False):
    mid=x+w/2
    lo=y+.76*h
    hi=y+.25*h
    a,b=x+.13*w,x+.87*w
    sw=12 if compact else 5
    add(rect(x,y,w,h,PANEL,INK,sw/2,10),
        line(mid,y,mid,y+.1*h,INK,sw*1.6),
        line(mid,y+.42*h,mid,y+h,INK,sw*1.6))
    if not compact:
        add(line(a,lo,b,lo,ORANGE,2,'8 6'),
            ctext(mid+80,lo+25,'直线撞墙',16,fill=ORANGE),
            ctext(a,lo+28,'起点',17,fill=BLUE),ctext(b,lo+28,'终点',17,fill=GREEN))
    add(path(f'M{a} {lo} L{a+w*.14} {hi} H{b-w*.14} L{b} {lo}',BLUE,sw))
    for xx,yy,col in [(a,lo,BLUE),(a+w*.14,hi,GREEN),(b-w*.14,hi,GREEN),(b,lo,GREEN)]:
        add(circle(xx,yy,sw*1.55,WHITE if yy==hi else col,col,sw*.7))


def cover():
    add(text(60,66,'论文方法图解  ·  共 8 张',18,MUTED,700),
        text(60,137,'ID-WM',61,INK,800),
        text(60,193,['Hierarchical World Models','with Implicit Dynamics'],33,INK,700),
        text(60,286,'先找门口，再决定每一步怎么走',26,BLUE,700),
        text(60,331,'Zhou et al.  ·  NYU / Meta-FAIR / AMI Labs  ·  NeurIPS 2026',17,MUTED),
        rect(60,369,680,283,PANEL,LINE,1.2,12),
        text(85,411,'两种搜索，共用一个目标',21,INK,700),
        text(85,456,['上层改变扩散初始噪声，得到不同的落脚点。','下层试走几步，找出能到达下个落脚点的动作。'],20,INK,lh=1.75),
        line(85,530,709,530,LINE),text(85,571,['01  时间尺度　　02  条件扩散　　03  噪声搜索　　04  动作执行',
                                          '05  换目标测试　　06  搜索预算　　07  视觉规划'],17,MUTED,600,lh=2))
    panel(768,53,772,365,'Wall  ·  门两边的点可以当作子目标','隔墙的两个点距离很近，走过去却要绕路。路线为概念示意。')
    door(812,156,680,231)
    panel(768,440,772,212,'PushT 随机目标  ·  状态输入，未增强，表 8')
    bars(798,525,457,[('单层，15 轮',21,MUTED),('单层，45 轮',28,ORANGE),('分层，15 轮',77,BLUE)],43,165)
    for i,(k,v) in enumerate([('状态  ·  随机目标，表 1','77%'),('状态  ·  随机目标增强版，表 1','100%'),('视觉  ·  相距 75 步，表 3','50%'),('视觉  ·  随机目标，表 3','26%')]):
        x=60+373*i
        add(rect(x,678,360,163,PANEL,LINE,1,10),text(x+24,750,v,40,BLUE,750),
            text(x+24,800,k,18,INK,600))


def bars(x,y,span,items,step=58,offset=152):
    for i,(label,val,col) in enumerate(items):
        cy=y+i*step
        a=x+offset
        w=span*val/100
        add(ctext(x,cy,label,18,anchor='start',weight=600),
            rect(a,cy-11,span,22,PANEL2,'none',0,3),rect(a,cy-11,w,22,col,'none',0,3),
            ctext(a+w+10,cy,f'{val}%',18,fill=col,weight=700,anchor='start'))


def hierarchy():
    begin(1,'时间尺度','五个子目标，为什么能覆盖 125 个环境步？','§3.2、表 7、10、11  ·  按默认配置展开一轮。下层的一步合并 5 个环境步，去噪迭代不消耗环境步。')
    panel(60,179,910,451,'① 把上层第一跳放大','圆点是状态，方块是动作块。虚线标出同一段时间。')
    for j,(label,count,step,y,col) in enumerate([('上层',5,25,311,BLUE),('下层',25,5,437,GREEN)]):
        add(ctext(89,y,label,20,fill=col,weight=700,anchor='start'),line(174,y,924,y,col,2))
        for i in range(count+1):
            xx=174+750*i/count
            add(circle(xx,y,9 if j==0 else 5,WHITE,col,2))
            if i<count and j:
                add(rect(xx+10,y-5,10,10,GREEN,GREEN,1,1))
            if not j or i<=5:
                add(ctext(xx,y+31,str(step*i),16,fill=col))
    for x in (174,324):
        add(line(x,362,x,424,LINE,2,'5 5'))
    add(ctext(249,389,'Δ = 5',18,fill=INK,weight=700),
        note(86,521,857,'5 个子目标 × 每段 5 个模型步 × 每步 5 个环境步 = 125 个环境步',BLUE,72,21))
    panel(990,179,550,451,'② 两层各自改什么？','同一套 CEM 搜索器，两类候选序列。')
    for j,(label,labs,col) in enumerate([('上层  ·  评估整条子目标链',['噪声序列 Z','DDIM','最终状态'],BLUE),
                                       ('下层  ·  每一段重新求解',['动作序列 A','前向模型','局部终点'],GREEN)]):
        y=305+153*j
        add(text(1017,y,label,19,col,700))
        chain(1017,y+19,labs,[144,116,126],[col]*3,54,66)
    takeaway(651,[('一轮的含义','先定整条链，再逐段执行','每一段开始前都能拿到新观测。'),
                   ('何时重排上层','整条计划执行完再检查','按算法 1、2，最多重规划 15 次。'),
                   ('三种步数','去噪步、模型步、环境步','一次 DDIM 采样可以包含许多去噪步。')])


def diffusion():
    begin(2,'条件扩散','为什么一串噪声能充当上层动作？','式 1–3，图 4、12  ·  学习从当前状态出发的未来分布。固定起点和采样设置后，同一份初始噪声会生成同一个子目标。')
    panel(60,178,895,453,'① 训练和规划走相反方向','训练时知道未来，从它构造去噪题。规划时只有当前状态与候选噪声。')
    for j,(title,labels,col,expl) in enumerate([
        ('训练  ·  DDPM',['未来状态 x₀','按 j 加噪','带噪样本 xⱼ'],BLUE,'给网络 xⱼ、j 和当前状态，让它估计这次加入的 ε。'),
        ('规划  ·  DDIM',['初始噪声 z','确定性去噪','候选子目标'],GREEN,'CEM 改动的是起始噪声。单次逆推途中不再额外抽噪声。')]):
        y=293+168*j
        add(text(87,y,title,19,col,700))
        chain(87,y+18,labels,[228,221,234],[col]*3,77,60)
        add(text(87,y+113,expl,18,INK))
    panel(976,178,564,453,'② 同一个起点，三个可能的未来','生成器提议，规划器比较。下图为示意。')
    for i,(yy,lab) in enumerate([(319,'靠近门'),(412,'沿墙走'),(505,'退回去')]):
        add(path(f'M1068 412 C1200 412 1230 {yy} 1360 {yy}',[GREEN,BLUE,ORANGE][i],3,arrow=True),
            circle(1368,yy,8,WHITE,[GREEN,BLUE,ORANGE][i],3),ctext(1443,yy,lab,18,fill=INK),
            ctext(1253,yy+(3 if i==2 else -27),'z'+str(i+1),18,fill=[GREEN,BLUE,ORANGE][i]))
    add(circle(1068,412,9,BLUE,BLUE),ctext(1068,446,'当前状态',18),
        note(1000,554,515,'目标参与打分。模型学习局部转移。',GREEN,51,17))
    takeaway(650,[('状态实验','50 步训练 / 50 步采样','固定时间间隔，从离线轨迹取样。'),
                   ('视觉实验','250 步训练 / 25 步采样','训练噪声日程和推理迭代数可不同。'),
                   ('证据边界','图 4 每组叠加 100 个样本','覆盖多种可能，仍需执行验证可达性。')])


def search():
    begin(3,'噪声搜索','终点更准的候选，为什么可能落选？','式 5、6  ·  一维教学例。每跳位移等于截在 [−3, 3] 内的 z。目标为 4，阈值 τ = 2，指数 p = 1。')
    panel(60,178,715,454,'① 两条候选链，从 0 出发','每个分量只罚超出 2 的部分，最后取平均。')
    for j,(name,z) in enumerate(demo.CANDIDATES.items()):
        y=298+j*167
        col=[BLUE,GREEN][j]
        add(text(88,y,f'{name}     z = {z}',20,col,700))
        states=[0]+demo.rollout(0,z,3)
        for a,b in zip(states,states[1:]):
            add(arrow(134+a*140,y+52,102+b*140,y+52,col,3))
        for pos in states:
            x=118+pos*140
            add(circle(x,y+52,17,WHITE,col,2),ctext(x,y+52,f'{pos:g}',16,fill=col,weight=700))
        add(text(88,y+113,f'终点误差平方 = {(4-states[-1])**2:g}　　平均越界量 = {demo.penalty(z):g}',18,INK))
    panel(796,178,744,454,'② 正则权重 α 改变排序','总代价 = 终点误差平方 + α × 平均越界量。越低越好。')
    for i in range(5):
        x=873+i*145
        y=542-i*57
        add(line(873,y,1453,y,LINE,1),ctext(845,y,f'{i/2:g}',15,fill=MUTED),ctext(x,566,str(i),16,fill=MUTED))
    for (name,z),col in zip(demo.CANDIDATES.items(),(BLUE,GREEN)):
        points=[(873+i*145,542-114*demo.upper_cost(z,4,i)) for i in range(5)]
        add(path('M'+' L'.join(f'{x} {y}' for x,y in points),col,3))
        for x,y in points:
            add(circle(x,y,5,WHITE,col,2))
    add(text(1470,321,'A',19,BLUE,700),text(1470,435,'B',19,GREEN,700),
        ctext(1163,598,'正则权重 α',17),node(1089,325,148,52,'α = 2 时打平',ORANGE,17),arrow(1163,385,1163,417,ORANGE,2))
    takeaway(650,[('α = 0','A 以 0 比 1 胜出','只按终点误差排序。'),
                   ('α = 2','两条链代价都为 1','上层还可以搜索新的候选，例如 (2, 2)。'),
                   ('α = 4  ·  教学外推','B 以 1 比 2 胜出','表 10 列出的权重只有 0 和 2。')])


def control():
    begin(4,'局部控制','下层学的是正向预测，怎么反推出动作？','式 4、算法 2  ·  每段固定一个局部目标，反复用前向模型试动作。下图用一维位置演示，数值为教学设定。')
    panel(60,179,1480,214,'① 训练  ·  给定动作，学会预测动作的后果')
    chain(89,251,['状态与动作历史','动作经 MLP 编码','Transformer','预测下一状态','与真值算平方误差'],
          [227,232,227,226,233],[BLUE,BLUE,BLUE,GREEN,ORANGE],69,77)
    add(text(89,365,'训练标签来自轨迹里的下一个状态。执行器不会收到这一步预测出来的状态向量。',18,MUTED))
    panel(60,413,869,429,'② 推理  ·  给定目标，让 CEM 找动作','从 0 到 2，每次最多走 1。只比较三步后的局部终点。')
    data=[('候选动作','预测位置序列','终点误差平方')]
    for a in [(1,0,0),(1,0,1),(-1,1,1)]:
        s=demo.rollout(0,a,1)
        data.append((str(a),'  →  '.join(map(str,s)),(2-s[-1])**2))
    table(88,526,[250,319,245],data,51,19,2)
    add(note(88,760,814,'CEM 保留低代价序列并更新采样分布。最后只执行选中的那一段。',GREEN,57,18))
    panel(951,413,589,429,'③ 一段结束，再读一次传感器','下一个子目标固定在 4，执行存在偏差。')
    for i,(label,x,col) in enumerate([('预测',2,BLUE),('实测',1.7,ORANGE)]):
        y=563+i*108
        add(ctext(1016,y,label,19,fill=col,weight=700),circle(1083,y,5,INK,INK),
            line(1083,y,1475,y,LINE,2),arrow(1083,y,1083+x*98,y,col,3),
            circle(1083+x*98,y,6,WHITE,col,3),circle(1475,y,7,GREEN,GREEN),
            ctext(1083+x*98,y+29,str(x),18,fill=col),ctext(1475,y+29,'4',18,fill=GREEN))
    add(note(977,760,537,'从 1.7 出发，下一段还要走 2.3。',ORANGE,57,18))


def results():
    begin(5,'状态实验','把终点换掉，哪些方法还能把 T 块推到位？','表 1  ·  成功率均值（%），三个随机种子。推杆与物体都要到位。右栏只比较未增强的随机目标。')
    panel(60,179,881,447,'① 六项任务，逐列比较','固定与随机目标各有两种数据条件。增强版采用平移和旋转。')
    data=[('方法','中型迷宫','墙','固定','随机','增强固定','增强随机')]
    data.extend((k,*v) for k,v in demo.STATE.items())
    table(86,281,[162,107,89,96,96,136,141],data,44,18,6)
    panel(961,179,579,447,'② PushT  ·  随机目标','同一个任务的两种指标，表 1 节选。')
    bars(987,302,327,[(k,demo.STATE[k][3],col) for k,col in zip(('GCBC','SL-WM','ID-WM'),(MUTED,ORANGE,BLUE))],49,111)
    table(989,449,[215,105,100,102],[('方法','GCBC','SL-WM','ID-WM'),('T 块覆盖率（%）',31,27,58)],50,17)
    add(text(989,592,'覆盖率只量物体的重叠面积，不考核推杆。',17,MUTED))
    takeaway(649,[('六项成功率等权  ·  复算','ID-WM 的均值为 96%','四项 PushT，两项导航。覆盖率未计入。'),
                   ('对比 GCBC  ·  均值 69.33%',f'相对提升 {demo.gain("GCBC"):.1f}%','绝对差约为 26.67 个百分点。'),
                   ('对比 SL-WM  ·  均值 40.83%',f'相对提升约 {demo.gain("SL-WM"):.0f}%','绝对差约为 55.17 个百分点。')])


def horizon():
    begin(6,'时间与算力','同样看约 25 个模型步，怎样分段更有效？','表 4、6–8  ·  左图用增强数据改变分段方式，右图用未增强数据比较重规划次数。两边都是状态版随机目标。')
    panel(60,178,820,453,'① PushT-Aug  ·  成功率（%）','列是每轮的子目标数，行是每一跳的时间半径 Δ。橙框标出默认配置。')
    add(ctext(140,304,'Δ',20,weight=700))
    for j,h in enumerate(demo.HORIZONS):
        add(ctext(240+94*j,304,str(h),19,weight=700))
    for i,row in enumerate(demo.SWEEP):
        y=354+i*56
        add(ctext(140,y,str(i+1),19,weight=700))
        for j,val in enumerate(row):
            x=240+j*94
            add(rect(x-44,y-25,88,50,mix(WHITE,BLUE,val/100),ORANGE if (i,j)==(4,2) else 'none',4,4),
                ctext(x,y,str(val),20,fill=WHITE if val>65 else INK,weight=700))
    panel(902,178,638,453,'② PushT  ·  成功率（%）','给单层模型三倍的重规划次数，近似匹配耗时。')
    bars(930,312,351,[(label,v,c) for label,v,c in zip(['单层 15 轮','单层 45 轮','分层 15 轮'],demo.BUDGET,[MUTED,ORANGE,BLUE])],64,141)
    add(line(930,491,1510,491,LINE),text(930,532,'表 6  ·  单张 L40S，每个目标的推理用时',18,INK,700),
        text(930,581,'SL-WM   16.93 秒　　·　　ID-WM   53.08 秒',21,BLUE,700))
    takeaway(650,[('表 4  ·  看对角线附近','1 × 25 得 6%，5 × 5 得 96%','每段都很短时，上层要连续猜很多次。'),
                   ('表 4  ·  固定 Δ = 5','子目标增至 25 个，降至 38%','拉长计划也拉长了搜索变量的序列。'),
                   ('读表提示','表 1 为 100%，表 4 为 96%','保留两次报告，分开解释主表与消融。')])


def vision():
    begin(7,'视觉规划','目标图离起点越远，排名会怎样变？','§4.6、表 3、5  ·  视觉 PushT 的前三组来自验证轨迹，随机组独立抽起点和终点。最后一栏没有已知步距。')
    panel(60,178,846,440,'① 视觉 PushT  ·  成功率（%）','只连已知间隔的三个点。虚线右侧为另一种取样协议。')
    for i in range(5):
        y=543-i*57
        add(line(148,y,869,y,LINE,1),ctext(117,y,str(i*25),16,fill=MUTED))
    add(line(656,287,656,562,LINE,2,'6 6'))
    xs=[214,391,568,769]
    for x,label in zip(xs,('25 步','50 步','75 步','随机目标')):
        add(ctext(x,581,label,17))
    for j,(k,data) in enumerate(demo.VISION.items()):
        col=[MUTED,ORANGE,BLUE][j]
        pts=[(x,543-v*2.28) for x,v in zip(xs,data)]
        add(text(486+129*j,281,k,17,col,700),path('M'+' L'.join(f'{x} {y}' for x,y in pts[:3]),col,3))
        for i,((x,y),v) in enumerate(zip(pts,data)):
            dx,dy=[(0,23),(-29,-9),(30,4)][j] if i==0 else (25,6)
            if i==1:
                dx,dy=[(0,22),(10,24),(0,-17)][j]
            if i==0 and j==2:
                dx,dy=-31,5
            if i==3 and not j:
                dx=-26
            add(circle(x,y,6,WHITE,col,3),ctext(x+dx,y+dy,str(v),17,fill=col,weight=700))
    panel(929,178,611,440,'② 两个层级用到的视觉信息','上层采样潜变量，下层使用 DINO-WM。')
    chain(956,298,['64 × 64 图像','预训练 VAE','4 × 8 × 8'],[152,150,143],[BLUE,BLUE,GREEN],54,63)
    add(text(957,412,'25 步  ·  HWM 领先 6 个百分点',20,ORANGE,700),
        text(957,451,'75 步  ·  ID-WM 领先 HWM 36 个百分点',20,BLUE,700),
        note(956,494,555,['HWM 是文献 [25] 的分层模型。','表 3 未测试 H-JEPA。'],ORANGE,91,18))
    takeaway(640,[('随机目标','ID-WM 成功率 26%','仍有约四分之三未成功。'),
                   ('路径效率  ·  状态版中型迷宫','成功时平均 163.9 步','同表 HIQL 用 34.1 步，分母仅含成功轨迹。'),
                   ('作者列出的局限  ·  §5','推理耗时，状态维数影响搜索','模拟环境的结果不能直接推广到真机。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    door(609,300,318,196,True)
    add(ctext(768,586,'ID-WM',83,fill=navy,weight=800))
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
    for i,draw in enumerate([cover,hierarchy,diffusion,search,control,results,horizon,vision]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
