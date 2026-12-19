"""H-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ['00-cover', '01-method-overview', '02-alignment', '03-training',
         '04-planning', '05-costs', '06-results', '07-droid']
ENVS = ['Visual AntMaze', 'FourRoom', 'OGBench Cube', 'Push-T']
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


def timeline(x, y, dx, dy):
    """One column per five environment steps."""
    add(rect(x+4*dx-23, y-32, 46, 2*dy+80, ORANGE_LL, ORANGE_L, 1, 7))
    for i, step in enumerate((4, 2, 1)):
        cy = y + i*dy
        add(text(x-110, cy+5, f'L{3-i}   × {5*step}', 15, BLUE, 700),
            line(x, cy, x+8*dx, cy, FAINT, 1.4))
        for k in range(0, 9, step):
            xx = x + dx*k
            col = ORANGE if k == 4 else BLUE
            add(circle(xx, cy, 13, col if k==4 else WHITE, col, 1.6),
                ctext(xx, cy, str(k//step), 14, fill=WHITE if k==4 else BLUE, weight=700))
    for k in range(9):
        add(ctext(x+dx*k, y+2*dy+34, str(k*5), 14,
                  fill=ORANGE if k==4 else MUTED, weight=700 if k==4 else 500))
    add(text(x-110, y+2*dy+39, '环境步', 14, MUTED))


def cover():
    add(text(60, 92, '论文方法图解 · 共 8 张', 17, MUTED, 700),
        text(60, 150, 'H-JEPA', 46, weight=800),
        text(60, 200, 'End-to-End Learning of Hierarchical', 25, weight=700),
        text(60, 234, 'World Models for Visual Planning', 25, weight=700),
        text(60, 274, '走迷宫时，高层先选下一个拐角，底层再决定脚怎么落', 19, weight=600),
        text(60, 302, 'Zhang、Terver、Rabbat、LeCun、Balestriero · NYU、AMI、Inria、Brown · arXiv 2610.06805v2', 13, MUTED),
        rect(60, 322, 680, 214, PANEL, LINE, 1.2, 12),
        text(84, 356, '一句话', 15, weight=700),
        text(84, 390, ['训练时，把同一段轨迹交给**不同时间尺度**的世界模型。底层每隔',
                       '**5 个环境步**预测一次，上面两层分别向前看 **10 步**和 **20 步**。',
                       '规划时，顶层先试几条绕墙路线，把选中路线上的**第一个预测状态**',
                       '交给中层。中层把它拆成更近的目标，底层据此找出关节动作。',
                       '机器人走完一小段，再看一眼周围的环境，重新规划。'], 16.5, lh=1.6),
        text(60, 568, '目录', 15, MUTED, 700))
    for i, title in enumerate(['方法总览与时间尺度', '状态采样与动作聚合', '预测、分布与逆动力学',
                               '从目标图到关节动作', '代价空间与分层搜索', '四项仿真任务的深度对照', 'DROID 离线机械臂轨迹']):
        add(text(60+(i%2)*350, 596+i//2*26, f'{i+1:02d}   {title}', 14.5))
    add(rect(790, 60, 750, 620, WHITE, LINE, 1.2, 12),
        tag(814, 82, '规划 · 绕过一堵墙（示意）', GREEN),
        rect(828, 130, 350, 168, PANEL, LINE, 1.5, 6),
        path('M1003 130 V236', MUTED, 12),
        path('M828 225 H882 M1116 225 H1178', FAINT, 8),
        line(861, 170, 1142, 170, ORANGE, 1.6, '5 5'),
        poly_arrow([(861,170),(938,170),(938,266),(1084,266),(1084,170),(1129,170)], GREEN, 3),
        circle(861,170,9,BLUE,WHITE), circle(1142,170,10,ORANGE,WHITE))
    for x,y in [(938,170),(938,266),(1084,266),(1084,170)]:
        add(circle(x,y,6,WHITE,GREEN,2.5))
    for k,(s,col) in enumerate([('当前状态', BLUE),('中间路标', GREEN),('最终目标', ORANGE)]):
        add(circle(1216,148+31*k,6,col if k!=1 else WHITE,col,2),
            text(1234,153+31*k,s,15,col,700))
    add(text(1208,251,['在第一个拐角，向下走会暂时离终点','更远，却离下一个路标更近。'],15,lh=1.55),
        line(814,320,1516,320,LINE,1,'4 4'), tag(814,342,'训练 · 同一段轨迹，三种预测步长', BLUE))
    timeline(959,414,63,54)
    add(note(814,600,702,'第 20 个环境步，顶层只需预测 1 次，中层要预测 2 次，底层要预测 4 次。',h=58,size=16))
    for i,(v,s) in enumerate([('18.0% → 73.3%','AntMaze · 单层 LeWM 到三层 H-JEPA'),
                               ('96.0%','FourRoom · 三层，在干扰物间穿过房门'),
                               ('60.0%','OGBench Cube · 三层，抓取方块'),
                               ('45.3%','Push-T · 两层，继续加深后成功率下降')]):
        x=60+i*375
        add(rect(x,712,355,118,PANEL,LINE,1.2,12),text(x+22,762,v,30,BLUE,800),
            text(x+22,796,wrap(s,311,14),14,MUTED))


def overview():
    begin(1,'方法总览','把同一段路分成三种步长，每层都学会预测下一步',
          '图 1、式 1 · 以 Visual AntMaze 为例。横向读每层的预测顺序，纵向看同一时刻怎样对应到不同的表示。')
    add(card(60,176,776,404,'① 三层模型的时间轴','圆圈里的数字是本层预测次数。底部刻度是环境实际经过的步数。'))
    timeline(216,302,69,74)
    add(note(80,510,736,'从第 0 步出发，L3 的第 1 个预测和 L1 的第 4 个预测指向同一时刻。'),
        card(854,176,686,404,'② 拆开一层 JEPA 看训练信号','本层把动作作为条件，用真实的下一时刻观测提供监督。'))
    for y,lab,enc,rep,c in [(268,'观测 x_{t}','状态编码器 E','z_{t}',BLUE),
                             (354,'动作 a_{t}','动作编码器','u_{t}',GREEN),
                             (454,'观测 x_{t+1}','状态编码器 E','z_{t+1}',ORANGE)]:
        add(node(878,y,104,44,lab,c),arrow(984,y+22,1012,y+22,c),
            node(1016,y,154,44,enc,c),arrow(1172,y+22,1200,y+22,c),
            node(1204,y,72,44,rep,c))
    add(node(1328,268,184,130,'因果预测器 P',BLUE,18,'输出下一状态预测'),
        arrow(1279,290,1324,290,BLUE),arrow(1279,376,1324,376,GREEN),
        box(1328,454,184,44,'均方误差',16),arrow(1420,400,1420,450,BLUE),
        arrow(1279,476,1324,476,ORANGE),text(1433,430,'预测值',13,BLUE),
        text(878,546,'两个时刻共享同一套状态编码器。各层的预测损失一起反向传播。',15,MUTED))
    for i,(title,desc,main,foot,col) in enumerate([
        ('L1 · 短程控制','64 × 64 图像和 27 维身体信息','5 × 8 维控制量 → 1 个动作块','每个状态含 256 维视觉特征和 128 维身体特征。',BLUE),
        ('L2 · 中程转移','隔一个 L1 状态取一次样','2 个动作块 → 4 维宏动作','状态用 MLP 编码，动作交给 Transformer 聚合。',GREEN),
        ('L3 · 远程转移','再对 L2 的时间轴做一次降采样','2 个中层宏动作 → 1 个顶层宏动作','每层都有自己的坐标系和动作条件预测器。',GREEN),
        ('规划 · 从上到下','从当前画面和目标画面出发','先选路标，再求动作','下层预测先向上投影，再和路标比较。',ORANGE)]):
        x=60+i*374
        add(card(x,598,358,248,title,accent=col,fill=PANEL), rect(x,598,5,248,col,'none',0,2),
            text(x+20,670,desc,15,MUTED), text(x+20,736,main,17,INK,700),
            text(x+20,794,wrap(foot,316,14),14,MUTED))


def alignment():
    begin(2,'跨层编码','状态隔点读取，动作要覆盖两次采样之间的整段路',
          '式 1 · 仿真上层的步幅 s = 2，窗口宽度 w = 1。大写字母表示上层，小写字母表示下层。')
    add(card(60,176,936,388,'① 从下往上读，哪些信息传到了上层？','蓝色箭头表示状态编码，绿色箭头表示动作聚合。灰色状态仍用于下层预测。'))
    for k in range(5):
        x=184+183*k
        add(node(x-34,421,68,44,f'z_{{{k}}}',MUTED if k%2 else BLUE),
            ctext(x,491,str(k*5),14,fill=MUTED))
        if not k%2:
            add(arrow(x,417,x,319,BLUE),text(x+8,373,'E',15,BLUE,700),
                node(x-34,271,68,44,f'Z_{{{k//2}}}'))
        if k<4:
            add(arrow(x+36,443,x+145,443,GREEN),chip(x+65,428,48,30,f'a_{{{k}}}',GREEN_LL,GREEN,GREEN,15))
    for k in range(2):
        x=184+k*366
        add(arrow(x+36,293,x+329,293,GREEN),node(x+132,273,102,40,f'A_{{{k}}}',GREEN),
            path(f'M{x+89} 420 V391 H{x+272} V420',GREEN,1.6),
            arrow(x+183,391,x+183,317,GREEN),
            chip(x+115,338,136,32,'动作编码器',GREEN_LL,GREEN,GREEN,14))
    for y,t in [(299,'上层'),(449,'下层'),(496,'环境步')]:
        add(text(80,y,t,15,MUTED,700))
    add(text(80,536,'读到 z_{2} 时，上层完成第一次转移。A_{0} 同时汇总 a_{0} 和 a_{1}，才能解释从 Z_{0} 到 Z_{1} 的变化。',16,INK,500),
        card(1014,176,526,388,'② 改变读取窗口，动作从哪里开始？','看每个窗口的最后一帧。切片采用左闭右开区间。'))
    for row in range(2):
        y=272+row*116
        add(text(1036,y+22,'w = '+str(row+1),16,INK,700))
        for st in (0,2):
            add(rect(1124+st*88,y,60+88*row,38,BLUE_LL,BLUE,1.4,7))
        for k in range(5):
            add(ctext(1154+88*k,y+19,f'z_{{{k}}}',16,fill=BLUE if k in (0,2) or (row and k<4) else MUTED))
        x=1154+88*row
        add(arrow(x,y+54,x+176,y+54,GREEN),
            ctext(x+88,y+76,'合并 a_{%d}、a_{%d}'%(row,row+1),15,fill=GREEN,weight=700))
    add(note(1034,490,486,'窗口变宽后，起点右移一格，动作数仍为 s。',GREEN),
        card(60,582,736,264,'③ 反推训练片段长度（表 3，按步幅推算）'))
    table(80,639,[108,170,190,228],[['模型深度','顶层状态数','底层状态数 n','含端点长度 5(n − 1) + 1']]+
          [[f'{i+1} 层',4,n,5*(n-1)+1] for i,n in enumerate([4,7,13,25])],36,15,3)
    add(card(814,582,726,264,'④ 以三层 AntMaze 为例，检查张量形状','B 代表批次大小。先对齐整段轨迹，再从每层取连续 4 个状态来训练。'))
    for k,(n,a) in enumerate([(13,40),(7,4),(4,4)]):
        y=664+k*43
        add(text(838,y+20,f'L{k+1}',15,INK,700))
        for j in range(n):
            add(rect(890+j*18,y,14,24,BLUE_L,BLUE,1,2))
        add(text(1150,y+19,f'B × {n} × 384',15,BLUE,700),text(1310,y+19,f'动作   B × {n-1} × {a}',15,GREEN,700))
    add(text(838,822,'每层取出的 4 个状态，错开一位后得到 3 对输入和目标。',15,MUTED))


def training():
    begin(3,'端到端训练','预测误差很低，模型记住了动作，还是只记住了厨房？',
          '§ 2.1、图 17、附录 L · 前两项约束用于仿真。DROID 的不同场景差异很大，作者又加入逆动力学监督。')
    add(card(60,176,920,224,'① 预测下一状态 · 教师强制（Teacher forcing）'))
    for k in range(3):
        x=86+k*184
        add(node(x,240,66,35,f'z_{{{k}}}'),node(x+72,240,66,35,f'u_{{{k}}}',GREEN),
            arrow(x+69,277,x+69,293,BLUE),arrow(x+69,333,x+69,349,BLUE),
            node(x,351,138,32,'目标  z_{%d}'%(k+1),ORANGE,15))
    add(node(86,295,506,36,'动作条件因果 Transformer  ·  三个位置并行预测',BLUE,15),
        grid(624,243,3,3,35,lambda r,c: BLUE if c<=r else PANEL2,sw=3),
        ctext(676,368,'因果掩码',14,fill=MUTED),
        text(756,254,['蓝格允许读取。','预测下一帧时，只能看','当前及过去的输入。'],15,lh=1.55),
        text(756,346,['若所有帧都给出同一个值，','均方误差也能降到零。'],15,ORANGE,600,lh=1.5),
        card(60,418,920,202,'② SIGReg · 把一批状态投到随机方向，检查分布（示意）'))
    for i in range(2):
        x=90+i*254
        col=BLUE if i else MUTED
        add(line(x,563,x+215,563,FAINT,1.2))
        vals=[1,3,7,13,20,25,20,13,7,3,1] if i else [0]*5+[28]+[0]*5
        for j,v in enumerate(vals):
            if v:
                add(rect(x+5+j*19,563-v*2.7,15,v*2.7,mix(WHITE,col,.65),'none',0,2))
        curve=' '.join(f'{x+u},{563-69*math.exp(-((u-107)/48)**2):.2f}' for u in range(0,216,3))
        add(path('M'+curve,ORANGE,1.5,dash='4 4'),
            ctext(x+107,591,('常数编码','分散的编码')[i],15,fill=col,weight=700))
    add(text(610,493,['橙色虚线代表标准高斯密度。','不同厨房各有一个编号，也可能让整批','表示分散开。同一厨房里手臂的位置','仍然可能完全丢失。'],16,lh=1.65),
        card(60,638,920,208,'③ 逆动力学模型（IDM）· 从状态变化反推动作（式 8）'))
    for x,w,s,col in [(84,172,'相邻状态 z_{t}，z_{t+1}',BLUE),(308,138,'IDM',GREEN),
                      (498,116,'动作预测',GREEN),(666,98,'误差',INK),(818,140,'sg(u_{t})',ORANGE)]:
        add(node(x,703,w,47,s,col))
    for a,b,c in [(258,305,BLUE),(448,495,GREEN),(616,663,GREEN),(816,767,ORANGE)]:
        add(arrow(a,726,b,726,c))
    add(text(84,788,['sg 表示停止目标动作这一支的梯度。状态编码器仍需利用前后差异解释机械臂做了什么。',
                     '若两帧只记录背景，就很难推断机械臂刚才向哪个方向移动。'],15,MUTED,lh=1.6),
        card(998,176,542,408,'仿真训练配置（表 4）','Visual AntMaze · 从头联合训练，批次大小 128'))
    table(1018,257,[156,166,180],[['模块','底层','上层'],['状态编码','ViT-Tiny','两层 MLP'],
          ['状态维度','256 + 128','384'],['预测器层数 / 头数','4 / 8','5 / 12'],['宽度 / 前馈宽度','192 / 1024','224 / 1536'],
          ['峰值学习率','5 × 10^{−5}','10^{−5}'],['SIGReg 权重','0.09','0.09']],37)
    add(text(1018,554,'AdamW · 前 1% 线性预热，之后按余弦衰减，共 5 轮。',15,MUTED),
        card(998,602,542,244,'为什么在 DROID 上加第三项？','回合间方差占总方差的比例（附录 L，约数）',fill=PANEL))
    for k,(t,v) in enumerate([('DROID',75),('Cube',28)]):
        y=693+k*42
        add(text(1020,y+17,t,15,INK,700),rect(1110,y,330,21,LINE,'none',0,4),
            hbar(1110,y,330,21,v/100,BLUE),text(1460,y+17,f'{v}%',16,BLUE,700))
    add(text(1020,794,['DROID 的差异更多来自不同回合。还要单独检查同一段','录像里，表示能否跟上手臂的运动。'],15,lh=1.5))


def planning():
    begin(4,'分层规划','上层选出第一个路标，下层怎样知道自己走到了？',
          '§ 2.2、附录 E · 下层要在同一时刻、同一表示空间核对目标。仿真每轮先跟踪一个子目标，执行一小段动作后再观察。')
    add(card(60,176,928,426,'① 相邻两层怎样交接（示意，s = 2，w = 1）'),
        tag(84,236,'上层 · 选路线',ORANGE),
        text(248,254,'按终点代价选出一条计划，保留它的第一步预测 q_{1}。',15,MUTED),
        node(88,286,112,50,'当前状态'),
        arrow(202,311,404,311,GREEN),chip(247,297,110,28,'宏动作',GREEN_LL,GREEN,GREEN,14),
        node(408,286,146,50,'第一步 q_{1}',ORANGE),
        arrow(556,311,670,311,BLUE,1.6,'5 5'),ctext(613,293,'继续推演',13,fill=MUTED),
        node(674,286,116,50,'末步预测'),line(792,311,852,311,INK,1.4,'4 4'),
        ctext(822,296,'代价',13),node(854,286,110,50,'最终目标',ORANGE),
        node(404,380,154,42,'比较平方距离',INK,16),
        arrow(481,338,481,377,ORANGE),
        tag(84,401,'下层 · 搜动作',BLUE),
        node(88,473,94,46,'当前状态'),node(250,473,94,46,'第 1 步'),
        node(408,473,146,46,'第 2 步预测'),arrow(184,496,247,496,GREEN),
        arrow(346,496,405,496,GREEN),ctext(216,480,'动作 1',13,fill=GREEN),ctext(375,480,'动作 2',13,fill=GREEN),
        arrow(481,471,481,425,ORANGE,2.4),text(498,452,'上层编码器 E',14,ORANGE,700),
        rect(634,372,330,156,PANEL,LINE,1.1,9),text(653,405,'跟踪 K 个路标要走几步？',16,INK,700),
        text(653,449,'H = K × s + w − 1',23,BLUE,700),
        text(653,494,'K = 1 时，H = 1 × 2 + 1 − 1 = 2',15,MUTED),
        text(84,566,'上层给的是预测状态。底层自己寻找动作，让第 2 步投影后尽量靠近 q_{1}。',16,INK,500),
        card(1006,176,534,426,'② 三层 AntMaze 的首轮规划（表 7）','从时刻 0 出发。横条长度表示每次求解覆盖的环境步数。'))
    for k,(lab,steps,n,s) in enumerate([('L3',5,20,'交给 L2 的路标在第 20 步'),
                                       ('L2',2,10,'交给 L1 的路标在第 10 步'),
                                       ('L1',2,5,'执行两个动作块，再次观测')]):
        y=272+91*k
        add(text(1030,y+21,lab,16,INK,700))
        for j in range(steps):
            col=GREEN if k==2 else ORANGE if not j else BLUE
            add(rect(1080+4.28*n*j,y,4.28*n-3,28,col,'none',0,3))
        add(text(1080,y+56,f'{steps} × {n} = {steps*n} 步',15,INK,700),text(1230,y+56,s,15,MUTED))
    add(note(1026,535,494,'剩余时间变短时，规划长度也会缩短。',ORANGE),
        card(60,620,844,226,'③ 每条候选要优化多少个数？（表 4、7，首轮推算）'))
    table(80,672,[170,172,132,170,160],[['求解器','时域 × 动作维度','变量数','候选数','覆盖环境步'],
            ['独立 LeWM','23 × 40',920,100,115],['H-JEPA 顶层','5 × 4',20,400,100],
            ['H-JEPA 中层','2 × 4',8,100,20],['H-JEPA 底层','2 × 40',80,100,10]],31,15,2)
    add(card(922,620,618,226,'④ 每一层怎样搜索动作？',fill=PANEL))
    for k,(label,detail) in enumerate([('初始化','上层用最近 4,000 个宏动作估计候选分布。'),
                                       ('优化','用 AdamW 更新动作，最多 90 次，代价停滞时早停。'),
                                       ('裁剪','限制上层动作各维落在第 2 至第 98 百分位之间。')]):
        add(chip(944,675+k*39,76,28,label,WHITE,LINE,INK,14),text(1036,695+k*39,detail,15))
    add(text(944,821,'三层依次求解，不能用 920 ÷ 20 推算加速倍数。',15,BLUE,700))


def bars(x, y, w, dx, dy, rows, limit, tick):
    """Origin x, first bar center y, dx for left labels. Add SE whiskers when supplied."""
    for v in range(0,limit+1,tick):
        xx=x+w*v/limit
        add(line(xx,y-29,xx,y+(len(rows)-1)*dy+30,LINE,1,'3 4' if v else None),
            ctext(xx,y-46,f'{v}%',13,fill=MUTED))
    for k,(s,v,err) in enumerate(rows):
        yy=y+dy*k
        col=BLUE if k==len(rows)-1 else FAINT
        end=x+w*v/limit
        add(text(x-dx,yy+6,s,16,BLUE if col==BLUE else INK,700 if col==BLUE else 500))
        if v:
            add(hbar(x,yy-13,w,26,v/limit,col))
        if err is not None:
            d=w*err/limit
            add(line(end-d,yy,end+d,yy,INK,1.5),line(end-d,yy-6,end-d,yy+6,INK),line(end+d,yy-6,end+d,yy+6,INK))
            value=f'{v:.1f} ± {err:.1f}'
        else:
            d=0
            value=f'{v}%'
        add(text(end+d+10,yy+6,value,16,BLUE if col==BLUE else INK,700))


def costs():
    begin(5,'代价空间与分层搜索','把终点距离换到高层计算，能解释多少提升？',
          '表 1、图 8 · 先固定三层 AntMaze 模型，只改打分空间。再看逐层选择子目标以后，规划结果有什么变化。')
    add(card(60,176,868,390,'① Visual AntMaze 成功率（%，三组种子的均值 ± 标准误）',
             '前三行只在底层搜索动作。最后一行同时改变了规划时域和子目标安排。'))
    bars(302,312,495,220,60,[('底层搜索 · L1 打分',16.7,1.8),('底层搜索 · 投影到 L2',20.7,4.8),
        ('底层搜索 · 投影到 L3',22.0,2.3),('完整分层规划',73.3,3.5)],80,20)
    add(text(80,544,'独立训练的单层 LeWM 为 18.0 ± 3.5%。第一行用的是三层模型内部的 L1。',15,MUTED),
        card(946,176,594,390,'② 两组实验分别改了什么？'),
        tag(968,235,'只换打分空间',MUTED))
    for y,s,c in [(279,'L1 预测终点',BLUE),(343,'L1 目标状态',ORANGE)]:
        add(node(970,y,144,40,s,c),arrow(1116,y+20,1152,y+20,c),
            node(1156,y,168,40,'相同的上层编码器',c,15),arrow(1326,y+20,1368,y+20,c))
    add(node(1372,279,144,104,'终点距离',INK,16,'仅更新 L1 动作'),
        line(968,404,1518,404,LINE,1,'5 4'),tag(968,424,'逐层规划',BLUE))
    for j,t in enumerate(['L3 选路标','L2 拆出近目标','L1 选动作']):
        x=970+j*198
        add(node(x,470,150,45,t,ORANGE if j<2 else GREEN))
        if j<2:
            add(arrow(x+152,492,x+195,492,INK))
    add(text(970,544,'每一层都有自己的预测器和待优化的动作。',15,MUTED),
        card(60,584,868,262,'③ 沿专家路径前进时，代价是否稳定下降？（表 10）',
             '两层模型 · 代价与时间的 Spearman 秩相关系数乘以 −1。越接近 1，下降趋势越稳定。'))
    table(80,659,[152,142,150,194,190],[['环境','L1 到终点','L2 到终点','H-JEPA 追子目标','HWM 追子目标'],
          ['AntMaze','0.48','0.68','0.94','0.94'],['FourRoom','0.56','0.85','1.00','0.92'],
          ['Cube','0.65','1.00','0.99','0.79'],['Push-T','0.75','0.77','0.89','0.85']],34,15,1)
    add(card(946,584,594,262,'怎样读这两个对照？',fill=PANEL),
        text(970,677,'+5.3 个百分点',27,BLUE,800),text(1194,674,'22.0% − 16.7%（均值差）',15,MUTED),
        text(970,716,['同样在底层找动作，换到高层打分后，平均成功率提高了 5.3 个',
                       '百分点。完整规划还改变了搜索过程，难以单独归因。'],15,lh=1.6),
        text(970,790,['左下表只检查专家走过的路线。即使代价沿路下降，规划器自己',
                       '也可能找不到这条路。'],15,MUTED,lh=1.6))


def results():
    begin(6,'仿真结果与数据量','三个任务在三层达到最高均值，Push-T 在两层之后明显下降',
          '表 1、3、9 · 左图按任务比较成功率，右图按模型深度比较每轮能用的训练片段。两图的百分数分母不同。')
    scores=[[18,39.3,73.3,63.3],[40.7,81.3,96,80],[32,47.3,60,55.3],[40,45.3,17.3,.7]]
    errors=[[3.5,3.7,3.5,7.7],[6.8,6.7,1.1,4],[6.1,2.7,5,4.4],[2.3,1.3,3.5,.7]]
    add(card(60,176,870,456,'① 任务成功率（%，均值 ± 标准误）','灰色为独立训练的单层基线，蓝色为 H-JEPA。黑框标出每一行的最高均值。'),
        line(453,273,901,273,FAINT,1),ctext(677,260,'H-JEPA',14,fill=BLUE,weight=700))
    for k,s in enumerate(['单层 LeWM','两层','三层','四层']):
        add(ctext(374+152*k,294,s,15,weight=700))
    for i,row in enumerate(scores):
        y=313+72*i
        add(text(82,y+25,ENVS[i],17,INK,700),
            text(82,y+48,['绕墙导航','干扰物环境下导航','抓取方块','推动 T 形物体'][i],14,MUTED))
        for j,v in enumerate(row):
            x=302+j*152
            best=v==max(row)
            add(rect(x,y,144,62,mix(WHITE,BLUE if j else FAINT,.065+.51*v/100),
                     INK if best else 'none',2 if best else 0,6),
                ctext(x+72,y+21,f'{v:.1f}',19,weight=800 if best else 500),
                ctext(x+72,y+45,f'± {errors[i][j]:.1f}',13,weight=500))
    add(card(948,176,592,456,'② 每轮训练片段数，占单层的百分比','AntMaze 和 FourRoom 的比例相同。Push-T 的平均回合长度约 125 步。'))
    for j,(s,c) in enumerate([('两项导航',BLUE),('Cube',GREEN),('Push-T',ORANGE)]):
        x=1004+j*158
        add(line(x,270,x+30,270,c,2.5),circle(x+15,270,4,c,c),text(x+40,275,s,14,INK,600))
    for v in range(0,101,25):
        y=558-v*2.35
        add(line(1036,y,1450,y,LINE,1,'3 4'),text(1021,y+5,f'{v}%',13,MUTED,anchor='end'))
    for j in range(4):
        add(ctext(1036+j*138,585,['单层','两层','三层','四层'][j],15,weight=500))
    for k,(r,c) in enumerate([([100,96,88,73],BLUE),([100,92,75,42],GREEN),([100,86,58,14],ORANGE)]):
        pts=[(1036+j*138,558-v*2.35) for j,v in enumerate(r)]
        add(path('M'+' L'.join(f'{x},{y}' for x,y in pts),c,2.6))
        for j,(x,y) in enumerate(pts):
            add(circle(x,y,5,WHITE,c,2.5))
            if j==3:
                add(text(x+14,y+6,f'{r[j]}%',16,c,800))
            if j==2 or (j==1 and k!=1):
                add(ctext(x+(-24 if k==1 else 0),y+[-19,19,20][k],f'{r[j]}%',14,fill=c,weight=700))
    for k,(title,main,detail,c) in enumerate([
        ('评估协议 · 图 6','每个环境 50 个测试任务',['先在平均规划预算不超过 100 TFLOPs 的配置里','选出候选数，再换任务测试。三组配对种子。'],BLUE),
        ('Cube · 规划时域','三层模型有时只求解两层',['顶层时域为 1 时跳过该层。因此不能把 60.0%','全部归功于三层规划器一起搜索。'],GREEN),
        ('Push-T · 训练片段','1,981,721 → 285,931',['片段不能跨回合。加深后每轮可用片段减少，','还需控制训练步数，才能判断下降原因。'],ORANGE)]):
        x=60+499*k
        add(card(x,650,482,196,title,accent=c,fill=PANEL),text(x+20,742,main,22,INK,700),
            text(x+20,790,detail,15,MUTED,lh=1.55))


def droid():
    begin(7,'真实视频 · DROID','机械臂直奔终点也能漏掉抓取，怎样给整条路径打分？',
          '图 9b、式 7、附录 J · 用 16 段留出的抓放视频离线评估。只比较末端的 xyz 平移轨迹，未执行真机闭环抓取。')
    add(card(60,176,720,394,'① 同一个终点，两条完全不同的路线（侧视示意）',
             '绿线沿示范下探、抓取、抬升。橙色虚线从起点直接移向放置处。'),
        rect(108,509,274,13,LINE,'none',0,3),rect(563,368,164,13,LINE,'none',0,3),
        rect(247,463,54,46,BLUE_L,BLUE,1.7,5),
        path('M116 296 L646 318',ORANGE,3,dash='9 7'),
        path('M116 296 C229 317 241 374 274 444 C323 305 387 271 480 273 Q575 276 646 318',GREEN,3),
        circle(116,296,8,BLUE,WHITE),circle(646,318,9,ORANGE,WHITE),
        text(102,275,'起点',15,BLUE,700),text(663,321,'终点',15,ORANGE,700),
        text(357,343,'直接移向终点',15,ORANGE,700),text(403,260,'沿示范抬升',15,GREEN,700),
        text(153,420,'下探抓取',15,GREEN,700),
        path('M274 448 V456 M236 484 V456 H312 V484',INK,3),
        line(274,318,274,435,FAINT,1.6,'4 4'),circle(274,444,6,WHITE,GREEN,2.3),
        text(292,388,'中途偏差',14,MUTED),text(235,547,'待抓物体',14,MUTED),
        text(611,405,'放置处',14,MUTED),
        note(408,455,344,'只比较净位移，两条路线得分相同。',ORANGE,h=60),
        card(798,176,742,394,'② 轨迹保真度（按论文图 9b 读取整数，约数）',
             'IDM 是逆动力学模型。HWM 让两层共享状态表示，H-JEPA 为各层学习各自的表示。'))
    bars(1008,318,432,186,56,[('单层，无 IDM',0,None),('单层，加 IDM',34,None),
         ('两层 HWM',35,None),('两层 H-JEPA',40,None)],50,10)
    add(text(820,545,'以静止为参照，40% 表示规划路径与专家路径的距离平均缩小约四成。',15,MUTED),
        card(60,588,562,258,'③ 离散 Fréchet 距离 d_{F} 怎样变成保真度？'),
        text(84,686,'保真度  =  1  −',19,INK,700),
        ctext(398,657,'d_{F}（规划路径，专家路径）',17,fill=BLUE,weight=700),
        line(247,678,549,678,INK,1.6),ctext(398,700,'d_{F}（静止路径，专家路径）',17,weight=600),
        text(84,749,['沿时间顺序匹配两条路径，允许快慢不同。完全重合得 100%，',
                     '停在起点得 0%，离专家比静止更远时还会得负分。'],15,lh=1.6),
        text(84,819,'夹爪始终张开，末端路径也可能拿到满分。',15,ORANGE,700),
        card(640,588,492,258,'④ 训练使用的两层模型（表 5）'))
    table(660,642,[154,144,154],[['参数','L1','L2'],['编码器','ViT-S/16','MLP（768）'],
         ['状态数 / 目标数','8 / 7','3 / 2'],['动作维度','7','3 × 7 → 8'],['状态正则权重','0.08','0.16'],
         ['IDM 权重','100','50']],31,14)
    add(card(1150,588,390,258,'一次规划覆盖整段视频',fill=PANEL),
        text(1170,678,'5 fps × 7.2 秒',24,BLUE,800),
        text(1170,719,['底层 36 步，上层 12 步，步幅为 3。','跟踪全部子目标，中间项权重为 0.5。','规划后没有新的观测反馈。'],15,lh=1.7),
        text(1170,819,'真机抓取成功率仍需单独验证。',15,INK,700))


def wechat_cover():
    """Use the series' 1536 × 1024 artboard and a compact central subject for both crops."""
    dest = Path(__file__).resolve().parents[2] / 'wechat' / 'src'
    dest.mkdir(parents=True, exist_ok=True)
    navy = '#1f4e9e'
    art = ['<svg xmlns="http://www.w3.org/2000/svg" width="1536" height="1024" viewBox="0 0 1536 1024">',
           rect(0,0,1536,1024,WHITE,'none',0,0),
           rect(519,307,498,324,WHITE,navy,18,20),
           path('M768 309 V513 M519 489 H599 M1017 489 H937',navy,18),
           path('M588 390 H676 V561 H860 V390 H949',GREEN,14,dash='3 25'),
           circle(588,390,23,navy,navy),circle(949,390,31,WHITE,ORANGE,9),
           circle(949,390,13,ORANGE,ORANGE)]
    for x in (676,860):
        for y in (390,561):
            art.append(circle(x,y,14,WHITE,GREEN,7))
    art.extend([ctext(768,751,'H-JEPA',96,fill=navy,weight=800,family='Inter, Noto Sans, Helvetica Neue, Arial, sans-serif'),'</svg>'])
    svg, png = dest/'cover.svg', dest/'cover-generated.png'
    svg.write_text(''.join(art),encoding='utf-8')
    if '--svg-only' not in sys.argv:
        raster(str(svg),str(png),1536,1024)
        crop = Path.home()/'.codex/skills/wechat-article/scripts/make_cover.py'
        subprocess.run([sys.executable,str(crop),str(png),str(dest.parent)],check=True)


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
    for i,draw in enumerate([cover,overview,alignment,training,planning,costs,results,droid]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
