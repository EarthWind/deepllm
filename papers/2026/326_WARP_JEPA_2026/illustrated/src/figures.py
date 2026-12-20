"""WARP-JEPA · paper-figure. Render figures, or --sync-article to refresh embedded images."""
from pathlib import Path
import subprocess
import sys

from lib import (BLUE, BLUE_L, BLUE_LL, FAINT, GREEN, GREEN_L, GREEN_LL, INK, LINE,
                 MUTED, ORANGE, ORANGE_LL, PANEL, PANEL2, arrow, box, card,
                 circle, ctext, footer, hbar, header, line, mix, path, poly_arrow,
                 raster, rect, render, tag, text)

NAMES = ['00-cover', '01-method-overview', '02-bridge', '03-feedback',
         '04-training', '05-selection', '06-results', '07-limits']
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


def center(x, y, s, col=INK, size=16, weight=600):
    return ctext(x, y, s, size, fill=col, weight=weight)


def route(x, y, show_average=False):
    """Two routes with identical endpoints. Their pointwise mean crosses the wall."""
    add(rect(x,y,382,186,PANEL,LINE,1.4,8),
        rect(x+173,y+52,36,82,MUTED,'none',0,4))
    for sign in (-1,1):
        yy = y+93+sign*64
        add(poly_arrow([(x+32,y+93),(x+117,y+93),(x+117,yy),
                        (x+265,yy),(x+265,y+93),(x+336,y+93)],
                       GREEN, 2.8 if sign<0 else 1.8, '5 5' if sign>0 else None))
        for xx in (x+117,x+265):
            add(circle(xx,yy,5,WHITE,GREEN,2))
    if show_average:
        add(line(x+32,y+93,x+349,y+93,INK,2,'6 4'),
            path(f'M{x+183} {y+85} l16 16 m-16 0 l16 -16',WHITE,3))
    add(circle(x+32,y+93,9,BLUE,WHITE),circle(x+349,y+93,10,ORANGE,WHITE))


def row(y, xs, labels, cols, h=54, size=16):
    assert len(xs) == len(labels) == len(cols)
    for i, ((x,w),s,c) in enumerate(zip(xs,labels,cols)):
        if i:
            add(arrow(xs[i-1][0]+xs[i-1][1]+2,y+h/2,x-3,y+h/2,c))
        add(node(x,y,w,h,s,c,size))


def cover():
    add(text(60,92,'论文方法图解 · 共 8 张',17,MUTED,700),
        text(60,150,'WARP-JEPA',46,weight=800),
        text(60,197,['World-Model-in-the-Loop Amortized Rollout',
                     'Planning for Frozen Hierarchical',
                     'Joint-Embedding Predictive Architectures'],23,weight=700,lh=1.32),
        text(60,292,'冻结分层世界模型，让每一层先提出多条路线，再选一条执行',19,weight=600),
        text(60,319,'Li、Zhou、Wang、Wang、Zhao、Lou、Li · 上海交通大学 · arXiv 2611.10806v1',14,MUTED),
        rect(60,342,680,194,PANEL,LINE,1.2,12),
        text(84,377,'一句话',15,weight=700),
        text(84,411,['顶层同时考虑 **32 条**宏动作序列，每写一步都读回模型预测的状态。',
                     '选好路线后，把**第一步的动作和预测状态**交给下层。下层并行提出',
                     '**16 种**两步接法，执行选中的动作，再根据新的观测重新规划。',
                     '在双层 Push-T 上，整回合耗时从 **25.27 秒**缩短到 **1.34 秒**。'],
             16.5,lh=1.68),text(60,568,'目录',15,MUTED,700))
    for i,s in enumerate(['在线求解与学习候选','父子层怎样交接','顶层的状态反馈与耗时','预测和模仿的两种监督',
                          '候选选优与动作平均','四个双层任务的主结果','尾段回退与时间分辨率']):
        add(text(60+i%2*350,596+i//2*26,f'{i+1:02d}   {s}',14.5))
    add(rect(790,60,750,620,WHITE,LINE,1.2,12),
        tag(814,82,'候选 · 从不同方向绕过障碍（示意）',GREEN))
    route(822,126)
    for j,(s,c) in enumerate([('当前状态',BLUE),('两条候选路线',GREEN),('最终目标',ORANGE)]):
        add(circle(1240,145+31*j,6,WHITE if j==1 else c,c,2),text(1258,150+31*j,s,15,c,700))
    add(text(1230,259,['上方实线为选中的路线。','逐步平均两条路线，','就会撞到中间的墙。'],15,lh=1.5),
        line(814,334,1516,334,LINE,1,'4 4'),tag(814,356,'推演 · 双层 Push-T 的一次规划',BLUE))
    for j,(lvl,a,b,c) in enumerate([('顶层','32 条 × 8 步','边生成边预测','首个子目标'),
                                     ('下层','16 条 × 2 步','并行推演并打分','执行 10 步')]):
        y=409+j*109
        add(text(820,y+32,lvl,16,weight=700))
        row(y,[(880,174),(1100,182),(1328,174)],[a,b,c],[GREEN,BLUE,ORANGE if j==0 else GREEN])
    add(poly_arrow([(1415,464),(1415,490),(970,490),(970,515)],ORANGE,1.8),
        note(814,599,702,'底部比较双层 Online GD 与 WARP-JEPA（TM）。成功率取三种子均值，时间单独测量。',h=57))
    for i,(value,caption) in enumerate([('18.8×','Push-T · 回合加速（表 S7）'),('40.8% → 64.7%','Push-T · 成功率（表 1）'),
                                       ('100.0%','FourRoom · 150 次全部成功（表 S2）'),('+33.3 个百分点','AntMaze · 多成功 50 次（表 S4）')]):
        x=60+i*375
        add(rect(x,712,355,118,PANEL,LINE,1.2,12),text(x+22,762,value,30,BLUE,800),
            text(x+22,796,caption,14,MUTED))


def overview():
    begin(1,'方法总览','同一个世界模型，怎样省掉每次选动作前的几十轮迭代？',
          '图 2、式 1–2、表 S8 · 蓝色是冻结的状态预测，绿色是动作候选，橙色是目标。灰色表示原求解过程。')
    add(card(60,176,931,237,'① Online GD · 每轮根据预测代价改写动作',
             '双层 Push-T 的顶层从 400 组初始动作出发。每一轮都要重新推演更新后的动作。'))
    row(261,[(85,164),(293,172),(509,175),(728,238)],
        ['初始动作序列','冻结预测器 P','比较终点与目标','求动作梯度，更新序列'],[MUTED,BLUE,ORANGE,MUTED])
    add(poly_arrow([(848,317),(848,371),(380,371),(380,319)],MUTED,1.8),
        center(614,353,'30–90 轮，允许早停',MUTED,15),
        text(87,378,'结束后选最低代价的轨迹。',15,weight=600),
        card(60,431,931,415,'② WARP-JEPA · 顶层按步推演，下层一次提出整段动作',
             'TM 表示顶层用因果 Transformer，下层用残差 MLP。两层的候选网络都在部署前训练。'))
    for j,(lab,labels,cols) in enumerate([
        ('顶层',['起点、目标','32 条宏动作序列','逐步预测 P₂','选首动作与子目标'],[ORANGE,GREEN,BLUE,ORANGE]),
        ('底层',['当前状态','16 对动作块','批量预测 P₁','选动作，执行 10 步'],[BLUE,GREEN,BLUE,GREEN])]):
        y=527+149*j
        add(text(82,y+34,lab,15,INK,700))
        row(y,[(141,135),(315,192),(546,158),(743,224)],labels,cols)
    add(poly_arrow([(625,525),(625,501),(411,501),(411,525)],BLUE,1.7),
        text(720,510,'反馈上一步预测',14,BLUE,600),
        poly_arrow([(856,583),(856,622),(412,622),(412,672)],ORANGE,2),
        center(640,606,'传递选中轨迹的第一步',ORANGE,15),
        note(82,766,886,'执行后重新观测，再从顶层开始。回合末段缺少父动作时，保留 10 轮梯度优化（见第 07 页）。',h=56))
    add(card(1009,176,531,375,'③ 两层分别省了多少时间？','双层 Push-T，单位为秒 / 回合。灰色为 Online GD，蓝色为 TM。'))
    for j,(name,old,new) in enumerate([('顶层',17.22,.31),('底层',7.31,.45)]):
        y=281+j*110
        add(text(1031,y+34,name,16,weight=700))
        for k,(v,c) in enumerate([(old,FAINT),(new,BLUE)]):
            add(hbar(1101,y+34*k,314,22,v/18,c,f'{v:.2f}',15,c if k else INK))
    add(note(1029,471,491,'两层都要换，才能同时减少两处反向计算。',h=55),
        card(1009,569,531,277,'④ 只换一层会怎样？（表 S6）','Push-T L2，种子 42。GD10 还把顶层预算缩短到 10 轮。'))
    table(1029,645,[123,100,131,137],[['顶层','底层','成功率','秒 / 回合'],['在线 GD','在线 GD','40.0%','25.27'],
          ['GD10','MLP','38.8%','5.55'],['MLP','在线 GD','49.6%','6.64'],['MLP','MLP','56.4%','1.43']],36,15,4)


def bridge():
    begin(2,'跨层规划','远处的终点用来选路线，第一步的终点交给下层',
          '§3、图 2、表 S1 · 双层 Push-T 的完整时域。蓝色是预测状态，绿色是动作，橙色标出子目标及其对应时刻。')
    add(card(60,176,942,411,'① 把 80 个环境步的计划放大到第一个 10 步',
             '横轴是环境步数。顶层每一步输出一个四维宏动作，底层每个动作块包含 5 个原始动作。'))
    for j in range(9):
        x=119+j*103
        if j<8:
            add(node(x+13,271,77,38,f'm_{{{j}}}',ORANGE if j==0 else GREEN,16))
        add(center(x,334,str(10*j),ORANGE if j==1 else MUTED,14),circle(x,290,6,WHITE,ORANGE if j==1 else BLUE,2))
    add(path('M119 351 L110 414 M222 351 L564 414',ORANGE,1.6,dash='5 5'),
        text(500,383,'第 1 个宏动作覆盖第 1–10 步',16,ORANGE,700))
    for j in range(10):
        x=111+j*46
        add(node(x,428,39,43,str(j+1),GREEN,15))
    for j in range(2):
        x=111+j*230
        add(path(f'M{x} 480 v9 h223 v-9',GREEN,1.5),center(x+111,511,f'动作块 u_{{{j}}}',GREEN))
    add(text(621,436,['上层用 8 步后的预测给路线打分。','下层只接第 1 个宏动作，','执行这 10 步后重新读取观测。'],16,lh=1.65),
        note(80,531,902,'宏动作是学习得到的四维向量。维度表示编码的长度，一步跨越的环境时间由步幅决定。',h=40),
        card(1020,176,520,411,'② 上下层怎样在同一时刻比距离？',
             '先选定同一条候选，再取它的第 0 个动作和第 1 个预测状态。'))
    row(267,[(1041,116),(1205,130),(1383,135)],['当前 z₂','宏动作 m₀','子目标 g₁'],[BLUE,GREEN,ORANGE])
    row(402,[(1041,116),(1205,130),(1383,135)],['当前 z₁','两个动作块','底层终点'],[BLUE,GREEN,BLUE])
    add(arrow(1270,323,1270,399,GREEN),text(1180,367,'指导动作',14,GREEN,600),
        arrow(1450,399,1450,325,BLUE),text(1362,367,'上层编码',14,BLUE,600),
        note(1040,484,480,['底层终点先映射到父层空间，再和子目标比较。','Push-T 还要比较两块动作编码后与 m₀ 的差距。'],ORANGE,h=78))
    add(card(60,605,815,241,'③ 逐项核对形状（省去额外热启动候选）'))
    table(80,657,[189,206,380],[['数据','形状','读法'],['顶层动作','B × 32 × 8 × 4','32 条计划，每条有 8 个四维宏动作'],
           ['顶层状态','B × 32 × 9 × D₂','8 次转移，加上起点共 9 个状态'],
           ['下层动作','B × 16 × 2 × 5d','每条候选含两块，原始动作维数为 d'],
           ['选中后执行','B × 10 × d','取胜者的 10 个原始动作，B 是批大小']],34,15,2)
    add(card(893,605,647,241,'④ 如果再加一层，最终执行几步？','图中每个方块代表该层一步，横向宽度与时间跨度成正比。'))
    for j,n in enumerate([1,2,4]):
        y=695+45*j
        add(text(917,y+17,f'L{3-j}',15,weight=700))
        for k in range(n):
            add(rect(966+300*k/n,y,300/n-4,24,GREEN if k<2 else GREEN_L,'none',0,4))
        add(text(1291,y+17,['1 × 20 步','2 × 10 步','先执行前两块，共 10 步'][j],15,weight=600))

def feedback():
    begin(3,'因果解码器','顶层每生成一个宏动作，就读回一次预测状态',
          '式 4、5，表 S11 · 候选维度并行，时间维度串行。每条路线都沿着自己的预测前进，最后直接复用终点。')
    add(card(60,176,925,392,'① 一步解码怎样把世界模型接进来？',
             '橙色为目标与条件，蓝色为预测状态，绿色为动作。初始状态来自当前观测，第一步的前一动作为零。'))
    for j,lab in enumerate(['起点','目标','目标 − 起点','有效时域','候选编号 k']):
        add(node(85+j*139,258,122,40,lab,ORANGE,15))
    add(text(797,285,'5 个条件向量',15,ORANGE,700),arrow(420,300,420,348,ORANGE),
        text(438,329,'交叉注意力',14,ORANGE,600))
    row(352,[(82,193),(320,200),(566,129),(740,220)],
        [['当前状态 zₜ','上个动作、步号'],['因果解码器','读当前及以前的查询'],'动作 mₜ',['冻结预测器 P','得到下一状态 zₜ₊₁']],
        [BLUE,INK,GREEN,BLUE],h=78,size=16)
    add(poly_arrow([(852,432),(852,479),(179,479),(179,433)],BLUE,2),
        center(521,462,'读回下一状态，继续生成',BLUE,15),
        note(80,504,885,'顶层用 1 层 Transformer，宽度 384，6 个注意力头。32 个候选各有自己的标识，与注意力头数无关。',h=43),
        card(1003,176,537,392,'② 多条候选同时生成（示意）',
             '每行是独立的轨迹，纵向同一列可同时计算。'))
    for j in range(5):
        add(center(1118+j*91,278,['起点','第 1 步','第 2 步','…','终点'][j],MUTED,14))
    for k in range(3):
        y=326+63*k
        add(text(1025,y+5,['k = 1','k = 2','k = 3'][k],15,weight=600))
        for j in range(5):
            x=1118+j*91
            if j<4:
                add(arrow(x+15,y,x+73,y,GREEN,1.7))
            add(circle(x,y,13,BLUE if k==1 and j else WHITE,BLUE,1.7),
                center(x,y,'z' if not j else str(j) if j<3 else '…' if j==3 else 'H',
                       WHITE if k==1 and j else BLUE,13))
    add(note(1024,492,495,['假设第 2 条终点代价最低，就取这条的首动作和首个预测。','无需再把 32 条候选全部推演一遍。'],h=57,size=14))
    add(card(60,586,887,260,'③ 一次顶层调用的时间分配（毫秒）',
             'Push-T 双层，8 步，32 条候选。绿色为生成，蓝色为循环内推演，橙色为额外评分。'))
    for i,(name,v,tot) in enumerate([('MLP',(.57,0,29.96),30.53),('TM',(10.39,30.95,.13),41.47)]):
        y=678+i*65
        add(text(82,y+21,name,16,weight=700))
        x=169
        for val,col in zip(v,[GREEN,BLUE,ORANGE]):
            if not val:
                continue
            w=val*15
            add(rect(x,y,w,34,col,'none',0,1))
            if w>110:
                add(center(x+w/2,y+17,f'{val:.2f}',WHITE,15))
            x+=w
        add(text(x+15,y+23,f'{tot:.2f} ms',17,weight=700))
    add(text(84,820,'小段读数：MLP 生成 0.57 ms，TM 末端评分 0.13 ms。',15,MUTED),
        card(965,586,575,260,'④ 每次查询能读到哪些信息？'))
    table(985,641,[188,107,120,120],[['顶层变体','初始状态','前一动作','新预测状态'],
           ['并行注意力','有','无','无'],['只反馈动作','有','有','无'],['反馈预测状态','有','有','有']],38,15,3)
    add(text(987,824,'一次调用的总耗时仍然包含生成和推演。',15,weight=600))


def training():
    begin(4,'候选网络训练','预测得最准的方案，和最像示范的方案，可以各赢一次',
          '式 3、附录 E · 世界模型参数冻结，动作输入仍然可求导。蓝色标出预测监督，橙色标出示范监督，绿色表示候选动作。')
    add(card(60,176,904,349,'① 同一组候选进入两条损失路径',
             '先在同一个样本的 K 条候选中比较，再在批次内求平均。两条分支各自寻找最小值。'),
        node(84,307,152,84,['候选网络','K 条动作序列'],GREEN),
        node(292,256,191,60,'冻结预测器 P',BLUE),
        node(292,384,191,60,'对照示范动作',ORANGE),
        node(535,256,194,60,['WTA · 最低代价','加少量平均代价'],BLUE,15),
        node(535,384,194,60,['BC · 与示范的','最小平方距离'],ORANGE,15),
        node(781,306,160,88,['总损失','WTA + λ × BC'],INK,16))
    for y,c in [(286,BLUE),(414,ORANGE)]:
        add(poly_arrow([(237,349),(261,349),(261,y),(290,y)],c),
            arrow(485,y,532,y,c),poly_arrow([(731,y),(757,y),(757,(350+y)/2),(779,(350+y)/2)],c))
    add(text(88,491,'训练时，梯度通过预测器回到候选网络。推理时没有示范，直接用预测代价比较轨迹。',16,weight=600),
        card(982,176,558,349,'② 最低代价的候选能分到多少权重？',
             '顶层 K = 32，ε = 0.05。假设最小值唯一，下面只看 WTA。'),
        text(1005,286,'0.95 × 最小代价  +  0.05 × 平均代价',21,BLUE,700))
    for k in range(32):
        x=1006+(k%16)*32
        y=319+(k//16)*37
        add(rect(x,y,26,27,BLUE if k==5 else BLUE_L,BLUE,1,3))
    add(text(1007,425,'深蓝格   0.95 + 0.05 / 32  =  0.9515625',16,BLUE,700),
        text(1007,457,'其余每格   0.05 / 32  =  0.0015625',16,weight=600),
        text(1007,495,'这是各项代价的系数，不能直接读作参数梯度占比。',14,MUTED))
    add(card(60,543,904,303,'③ 手算一次选优（教学例子）',
             '从 0 出发，每步把动作加到当前位置。目标为 4，示范为 (1, 2)。这里省去实现中的归一化。'))
    rows=[['候选','两步动作','终点','终点误差平方','与示范的平方距离'],
          ['A','(2, 2)','4','0   ← WTA','1'],['B','(1, 2)','3','1','0   ← BC'],['C','(0, 1)','1','9','2']]
    add(rect(489,660,208,39,BLUE_LL,'none',0,4),rect(697,699,246,39,ORANGE_LL,'none',0,4))
    table(80,621,[88,180,141,208,246],rows,39,16)
    add(text(83,818,'WTA = 0.95 × 0 + 0.05 × (0 + 1 + 9) / 3 ≈ 0.167',17,BLUE,700),
        text(609,818,'BC = min(1, 0, 2) = 0',17,ORANGE,700),
        card(982,543,558,303,'④ 两层分别训练（表 S10）'))
    table(1002,602,[162,188,168],[['设置','顶层','下层'],['网络','Transformer','残差 MLP'],
           ['学习候选数','32','16'],['模仿权重 λ','0.05','1'],['更新步数','30,000','30,000']],36,15)
    add(text(1004,819,'AdamW · 批量 256 · 预热 1,000 步后余弦衰减',15,MUTED))


def selection():
    begin(5,'候选选优','同样有 32 套动作，选一条比取平均多做成 30 个任务',
          '表 3、S12 · Push-T 双层，已发布的世界模型权重，全 MLP 候选网络。闭环测 150 个探索任务，离线测 192 个片段。')
    add(card(60,176,893,414,'① 给模型的选项和选法都重要',
             '横条表示闭环成功率。右列为离线终点代价中位数，越小表示模型预测的终点越接近目标。'))
    for j in range(6):
        x=274+84*j
        add(center(x,276,f'{10*j}%',MUTED,14),line(x,297,x,556,LINE,1,'3 4'))
    add(center(858,276,'离线代价',MUTED,14))
    for j,(s,v,cost) in enumerate([('随机抽 32 条',0,275.0),('MeanHead 取平均',28,314.8),
                                  ('学习候选  K = 1',18.7,278.9),('K = 4',38.7,165.3),
                                  ('K = 8',42,130.2),('K = 32',48,73.7)]):
        y=307+47*j
        col=FAINT if j<2 else BLUE if j==5 else mix(BLUE,WHITE,.42)
        add(text(82,y+15,s,16,BLUE if j==5 else INK,700 if j==5 else 500),
            hbar(274,y,420,20,v/50,col,f'{v:.1f}%',15,BLUE if j==5 else INK),
            center(858,y+10,f'{cost:.1f}',BLUE if j==5 else INK,16))
    add(card(971,176,569,414,'② 两条都能绕过墙，平均却会撞上去',
             '示意图用两条路线解释，实际实验对 32 组动作求平均。'))
    route(1065,256,True)
    add(center(1256,473,'绿线为候选，灰色虚线表示平均路线。',MUTED,15),
        note(993,498,524,['平均动作做成 42 / 150 个任务。','用世界模型选一条，做成 72 / 150 个。'],h=70,size=16),
        card(60,608,893,238,'③ 选完再精修五轮，改善能重复出现吗？（表 S12）'))
    table(80,666,[176,131,138,138,135,134],[['方案','离线代价','探索 150','确认 200','合计 350','秒 / 回合'],
          ['选优后直接执行','73.7','48.0%','53.5%','51.1%','2.31'],
          ['追加 5 轮 GD','23.2','52.0%','49.5%','50.6%','5.96']],38,15,1)
    add(text(82,819,'合并检验 p = 0.91。预测代价下降，闭环成功率没有稳定改善。',16,weight=600),
        card(971,608,569,238,'两套实验不要混在一起',fill=PANEL),
        text(993,695,'48.0% 与 64.7% 对应不同实验',22,BLUE,700),
        text(993,736,['本页用公开权重和 RTX 4090，研究候选选择。','下一页用另训的三份权重，时间在 H200 上单独测量。','两数之差不能解释为换用 Transformer 的收益。'],16,lh=1.8))

def results():
    begin(6,'仿真结果 · 双层模型','Push-T 回合加速最多，AntMaze 成功率提升最大',
          '表 1、S2、S4、S7 · 全部比较双层 Online GD 和 WARP-JEPA（TM）。左图按任务统计成功率，右图用独立实验计时。')
    data=[('Push-T',40.8,64.7,23.9,25.27,1.34,18.8),('FourRoom',83.3,100.,16.7,45.08,2.93,15.4),
          ('AntMaze',45.3,78.7,33.3,78.87,5.69,13.9),('Cube',48.,74.,26.,3.44,1.19,2.9)]
    add(card(60,176,843,384,'① 三个种子的平均成功率（%）',
             '灰点为在线梯度优化，蓝点为 TM。最右列用原始成功次数之差计算百分点。'),
        card(921,176,619,384,'② 平均回合耗时（秒）和加速倍数',
             '同一张 H200，种子 42，前 10 个官方任务。时间包含编码、仿真和尾段回退。'))
    for v in range(0,101,25):
        x=237+4.62*v
        add(center(x,273,f'{v}%',MUTED,14),line(x,293,x,526,LINE,1,'3 4'))
    add(center(830,273,'增量',MUTED,14),text(945,279,'任务',15,MUTED,600),
        text(1060,279,'Online GD  →  TM',15,MUTED,600),text(1318,279,'整回合加速',15,MUTED,600))
    for i,(s,a,b,delta,t0,t1,speed) in enumerate(data):
        y=318+i*63
        xa,xb=237+4.62*a,237+4.62*b
        add(text(81,y+6,s,17,weight=700),line(xa,y,xb,y,BLUE_L,7),
            circle(xa,y,7,FAINT,WHITE,1),circle(xb,y,8,BLUE,WHITE,1),
            text(xa-12,y+5,f'{a:.1f}',15,MUTED,600,'end'),
            text(xb+13,y+5,f'{b:.1f}',15,BLUE,700),center(830,y,f'+{delta:.1f}',BLUE,18,800 if i==2 else 600),
            text(945,y+6,s,16,weight=600),text(1060,y+6,f'{t0:.2f}  →  {t1:.2f}',16,weight=500),
            hbar(1250,y-10,190,20,speed/20,BLUE,f'{speed:.1f}×',16,BLUE))
    add(card(60,579,843,267,'③ 顶层一定要读回预测状态吗？（表 S4）',
             'MM 的两层都是 MLP。这里只替换顶层，用配对检验比较 TM 与 MM。'))
    table(80,655,[142,110,125,118,141,166],[['任务','顶层步数','MM','TM','差值 / 百分点','配对检验 p'],
        ['Push-T','8','55.9%','64.7%','+8.8','0.000017'],['FourRoom','12','92.0%','100.0%','+8.0','0.00049'],
        ['AntMaze','9','78.7%','78.7%','0.0','1.00'],['Cube','2','80.7%','74.0%','−6.7','0.14']],34,15)
    add(card(921,579,619,267,'④ 用原始次数还原增量（表 S2）'),
        text(943,666,'AntMaze    (118 − 68) / 150  ≈  33.3%',21,BLUE,700),
        text(943,701,'若直接用显示值相减，78.7 − 45.3 会多出 0.1 个百分点。',15,MUTED),
        line(943,727,1517,727,LINE,1,'4 4'),
        text(943,769,'Push-T       (485 − 306) / 750  ≈  23.9%',21,BLUE,700),
        text(943,808,'Push-T 每种子 250 个任务，其他三个环境每种子各 50 个。',15,MUTED))


def limits():
    begin(7,'规划边界','尾段还要做多少次梯度求解？顶层会漏掉哪些接触细节？',
          '§4.1、表 S2、S8、S9 · 左侧看尾段的调用次数，右侧看改变时间步幅后的任务成败。两边分母不同。')
    add(card(60,176,770,278,'① 顶层时域缩短到 1，父动作从哪里来？',
             '双层模型每次重新规划都检查当前时域。上层被跳过后，底层直接面对实际任务目标。'),
        node(82,284,132,64,'当前时域 h',INK),
        node(292,252,202,50,'有父动作和子目标',ORANGE),
        node(292,361,202,50,'缺少父动作',MUTED),
        node(561,252,244,50,'16 条候选中选优',GREEN),
        node(561,361,244,50,'回退到 10 轮 GD',MUTED),
        poly_arrow([(216,316),(249,316),(249,277),(289,277)],ORANGE),
        poly_arrow([(216,316),(249,316),(249,386),(289,386)],MUTED),
        text(222,261,'h ≥ 2',14,ORANGE,700),text(222,414,'h = 1',14,MUTED,700),
        arrow(496,277,558,277,GREEN),arrow(496,386,558,386,MUTED),
        card(60,472,770,374,'② 双层底层求解中，有多少次回退？',
             '绿色为有父动作的候选选优，灰色为尾段梯度求解。分母是底层求解器的总调用次数。'))
    for i,(s,k,n) in enumerate([('Push-T',30,100),('FourRoom',30,220),('AntMaze',50,360),('Cube',30,40)]):
        y=566+i*55
        w=390*(1-k/n)
        add(text(82,y+17,s,16,weight=700),
            rect(210,y,390,24,FAINT,'none',0,3),rect(210,y,w,24,GREEN,'none',0,3),
            center(668,y+12,f'{k} / {n}',INK,15),center(773,y+12,f'{k/n:.0%}',INK,16,700))
    add(text(83,816,'Push-T 和 Cube 都回退了 30 次，但占比分别为 30% 和 75%。',16,weight=600),
        card(848,176,692,416,'③ 顶层一步跨得越远，越难看清短暂接触',
             'Push-T 在不同深度下的结果。灰条为 Online GD，蓝条为 TM、TMM、TMMM。'))
    for j in range(4):
        x=1050+j*124
        add(center(x,273,f'{20*j}%',MUTED,14),line(x,290,x,506,LINE,1,'3 4'))
    for i,(stride,gd,tm) in enumerate([(10,40.8,64.7),(20,15.2,17.9),(40,.1,1.2)]):
        y=306+74*i
        add(text(870,y+16,f'{i+2} 层',17,weight=700),text(870,y+39,f'顶层一步跨 {stride} 步',14,MUTED))
        for k,(value,c) in enumerate([(gd,FAINT),(tm,BLUE)]):
            add(hbar(1050,y+26*k,434,17,value/70,c,f'{value:.1f}%',14,BLUE if k else INK))
    add(note(868,523,652,'四层中表现最好的 TMMM 仅成功 9 / 750 次。时间采样过粗是作者给出的解释。',h=47),
        card(848,610,692,236,'④ 求解器再快，也还有编码与仿真（AntMaze 四层）'))
    table(868,668,[145,175,154,178],[['方案','各层求解合计','其余开销','整回合'],['在线 GD','约 89.42 秒','3.03 秒','92.45 秒'],
          ['TMMM','约 4.18 秒','2.97 秒','7.15 秒']],36,15,2)
    add(text(870,815,'用总时长减去其余开销估算，求解加速约 21 倍，整回合加速 12.9 倍。',15,weight=600))


def wechat_cover():
    """One SVG with two routes. Fit both crops using paper-craft-skills."""
    dest = Path(__file__).resolve().parents[2] / 'wechat' / 'src'
    dest.mkdir(parents=True, exist_ok=True)
    navy = '#1f4e9e'
    art = ['<svg xmlns="http://www.w3.org/2000/svg" width="1536" height="1024" viewBox="0 0 1536 1024">',
           rect(0,0,1536,1024,WHITE,'none',0,0),
           rect(487,300,562,320,WHITE,navy,17,21),
           rect(740,404,56,112,navy,'none',0,7),
           path('M550 460 H619 Q637 460 637 478 V535 Q637 553 655 553 H881 Q899 553 899 535 V478 Q899 460 917 460 H983',GREEN,11,dash='3 24'),
           path('M550 460 H619 Q637 460 637 442 V385 Q637 367 655 367 H881 Q899 367 899 385 V442 Q899 460 917 460 H983',GREEN,14),
           circle(550,460,22,navy,navy),circle(983,460,29,WHITE,ORANGE,9),
           circle(983,460,12,ORANGE,ORANGE)]
    for x in (637,899):
        art.append(circle(x,367,15,WHITE,GREEN,7))
    art.extend([ctext(768,728,'WARP-JEPA',92,fill=navy,weight=800,
                      family='Inter, Noto Sans, Helvetica Neue, Arial, sans-serif'),'</svg>'])
    svg = dest/'cover.svg'
    svg.write_text(''.join(art),encoding='utf-8')
    if '--svg-only' not in sys.argv:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp)/'cover-generated.png'
            raster(str(svg),str(png),1536,1024)
            crop = Path.home()/'.codex/skills/wechat-article/scripts/make_cover.py'
            subprocess.run([sys.executable,str(crop),str(png),str(dest.parent)],check=True)



def sync_article():
    """Refresh the WeChat JPEGs by matching story alt text. Keep hand-edited copy intact."""
    import base64
    import io
    import re
    from PIL import Image

    root = Path(__file__).resolve().parents[2]
    story = (root / 'WARP_JEPA_2026_storytelling.html').read_text(encoding='utf-8')
    target = root / 'wechat/wechat.html'
    article = target.read_text(encoding='utf-8')
    sources = re.findall(r'<img src="illustrated/([\w-]+)\.png" alt="([^"]+)"', story)
    by_alt = {alt: name for name, alt in sources}
    pattern = r'(<img src="data:image/jpeg;base64,)[^"]+(" alt="([^"]+)")'
    labels = [match[2] for match in re.findall(pattern, article)]
    if not labels or len(labels) != len(sources) or sorted(labels) != sorted(by_alt):
        raise ValueError('Check the number of figures and their alt text in both articles.')

    def embed(match):
        path = root / 'illustrated' / (by_alt[match[3]] + '.png')
        with Image.open(path) as image:
            rgb = image.convert('RGB')
            rgb.thumbnail((2048, 1152), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, 'JPEG', quality=91, subsampling=0, optimize=True)
        return match[1] + base64.b64encode(buf.getvalue()).decode('ascii') + match[2]

    target.write_text(re.sub(pattern, embed, article), encoding='utf-8')
    print(f'Updated {len(labels)} figures in {target}')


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
    if '--sync-article' in sys.argv:
        sync_article()
        sys.exit(0)
    for i, draw in enumerate([cover, overview, bridge, feedback, training, selection, results, limits]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i], ''.join(P), scale=2.56)
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
