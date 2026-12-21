"""Mid-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ['00-cover', '01-midpoint', '02-training', '03-control', '04-depth', '05-representations', '06-ablation', '07-balance']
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


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code'))
from mid_jepa_minimal import TASKS, GC, NATIVE, rollout, tail, gain


def dot(x, y, label, col, solid=True, r=19):
    add(circle(x,y,r,col if solid else WHITE,col,2),
        ctext(x,y,label,17,fill=WHITE if solid else col,weight=700))


def maze(x, y, dual=False):
    """Schematic only. The grey wall separates endpoints, with gaps above and below."""
    add(rect(x,y,604,294,PANEL,LINE,1,10),rect(x+271,y+67,62,160,'#64748B','none',0,7),
        line(x+58,y+147,x+547,y+147,FAINT,2,'7 7'))
    for v in ([37,257] if dual else [37]):
        add(poly_arrow([(x+58,y+147),(x+168,y+147),(x+168,y+v),
                        (x+436,y+v),(x+436,y+147),(x+526,y+147)],GREEN,4,r=16),
            circle(x+302,y+v,12,ORANGE,WHITE,2))
    add(circle(x+58,y+147,13,BLUE,WHITE,2),circle(x+547,y+147,16,WHITE,GREEN,4),
        circle(x+547,y+147,8,GREEN,'none'),ctext(x+58,y+190,'起点',17,fill=BLUE,weight=700),
        ctext(x+547,y+190,'终点',17,fill=GREEN,weight=700),
        path(f'M{x+292} {y+137} l20 20 M{x+312} {y+137} l-20 20',WHITE,4))
    if not dual:
        add(ctext(x+302,y+258,'几何中点在墙内',18,fill=MUTED),
            text(x+330,y+29,'走到一半时',17,ORANGE,700))


def ticks(x,y,dx,k):
    add(line(x,y,x+8*dx,y,LINE,3))
    for t in range(0,9,8>>k):
        fresh=0<t<8 and t%(16>>k)!=0
        dot(x+t*dx,y,str(t),BLUE if t in (0,8) else ORANGE if fresh else GREEN,fresh or t in (0,8),17)


def cover():
    add(text(60,84,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,150,'Mid-JEPA',50,INK,800),
        text(60,202,['Learning Representations and Control','through Multiscale Goal Decomposition'],26,INK,700),
        text(60,292,'起点和终点隔着墙，走到一半会在哪里？',22,BLUE,700),
        text(60,327,'Hu 等  ·  北京大学、Physis AI  ·  arXiv 2612.03235v1  ·  2026',17,MUTED),
        rect(60,359,680,164,PANEL,LINE,1.2,12),text(84,396,'一句话',18,INK,700),
        text(84,434,['给定一段轨迹的首尾画面，预测**半程时刻的视觉特征**。',
                     '把预测结果当成新的端点，继续对半分。训练时从每段学动作，',
                     '执行时按时间顺序使用这些子目标，每个目标只引导**一次动作**。'],18,lh=1.65),
        text(60,573,'目录',18,INK,700))
    for i,s in enumerate(['递归预测时间中点','三种监督与梯度','执行和重新规划','细分深度的影响','冻结表示的对比','动作和的贡献','均分与多路径的局限']):
        add(text(60+(i%2)*333,610+(i//2)*30,f'0{i+1}   '+s,17))
    panel(776,60,764,642,'用一次绕墙理解时间中点','教学示意。橙点取自一条可能的轨迹，墙上的叉表示直线中点。')
    maze(856,159)
    add(text(818,501,'8 步训练窗口  ·  先补 4，再补 2 和 6',18,INK,700))
    for j in (1,2):
        add(text(822,491+j*76,f'第 {j} 轮',17,MUTED,600))
        ticks(932,484+j*76,68,j)
    for i,(v,l) in enumerate([('+13.1 个百分点','表 2  ·  换编码器，统一训练控制头'),('+11.7 个百分点','表 1  ·  固定模型，各任务取最佳策略'),('27.27% → 21.80%','LIBERO-Goal  ·  深度从 3 加到 6'),('1 个目标 → 1 步','算法 1  ·  动作后刷新现实观测')]):
        add(box(60+374*i,733,358,109,v,26,PANEL,LINE,1.2,10,ORANGE if i==2 else BLUE,750,sub=l,sub_size=16))


def midpoint_page():
    begin(1,'方法总览  ·  图 1，式 3','只给两端，怎样补出八步轨迹里的七个中间状态？','蓝色是原始端点，橙色是本轮新增的预测，绿色是保留下来的旧预测。横轴表示离线轨迹中的时间下标。')
    panel(60,177,870,454,'① 每次把已知区间分成两段','同一轮的区间可以并行。下一轮必须等上一轮的结果。')
    for k in range(4):
        y=297+k*86
        if k:
            for j in range(1,2**k,2):
                dx=85*(8>>k)
                x=192+j*dx
                for sign in [-1,1]:
                    add(arrow(x+sign*dx,y-66,x+sign*8,y-19,FAINT,1.5))
        ticks(192,y,85,k)
        add(text(84,y+6,'端点' if not k else f'第 {k} 轮',18,INK,650))
    add(text(86,612,'中点序列按生成轮次为  4  →  2、6  →  1、3、5、7。执行时按时间重新排列。',17,MUTED))
    panel(949,177,591,454,'② 共享的中点预测器 M','两端各 192 维。两条支路输出相同维度，逐项相加。')
    add(node(975,303,135,67,'端点 u、v',BLUE,18),
        node(1173,267,208,58,'(u + v) / 2',BLUE,20),node(1173,352,208,58,'拼接 → 残差网络',GREEN,18),
        poly_arrow([(1110,336),(1140,336),(1140,296),(1170,296)],BLUE,2),
        poly_arrow([(1110,336),(1140,336),(1140,381),(1170,381)],GREEN,2),
        poly_arrow([(1381,296),(1467,296),(1467,316)],BLUE,2),
        poly_arrow([(1381,381),(1467,381),(1467,361)],GREEN,2),plus_node(1467,338,19),
        poly_arrow([(1486,338),(1510,338),(1510,467),(1428,467)],INK,2),
        node(1070,437,355,60,'预测中点  w = M(u, v)',ORANGE,20),
        note(975,534,539,'均值给出起点，残差允许预测偏离直线。',ORANGE,65,19))
    takeaway(655,[('序列长度','8 个动作  ·  9 帧观测','从 0 到 8，每个相邻帧对对应一次动作。'),('计算总量','1 + 2 + 4 = 7 次预测','需要填入七个位置，计算量仍随长度增长。'),('最长依赖链','3 轮，最深路径为 4 → 2 → 1','并行机会增加，不能直接推算实际加速比。')])


def training():
    begin(2,'训练  ·  式 3–5，附录算法 S1','同一个中点，既要像真实画面，又要能指导下一步','按算法 S1 标注根与非根的区别。停止梯度只作用于中点损失的真实标签，预测分支继续参与反向传播。')
    panel(60,178,828,458,'① 预测沿树向下传，细层损失沿树回传','以区间 [0, 8] 为例，编码器 f 在所有真实帧之间共享。')
    add(node(88,290,176,62,'真实端点  0, 8',BLUE,18),arrow(264,321,339,321,BLUE,2),
        node(344,290,146,62,'共享 M',INK,19),arrow(490,321,581,321,INK,2),
        node(586,290,263,62,'预测中点  4',ORANGE,20),
        node(88,399,176,61,'帧 4 → f',BLUE,18),arrow(264,429,367,429,BLUE,2),
        text(292,418,'停梯度',15,BLUE,700),node(372,399,180,61,'中点 MSE',INK,18),
        poly_arrow([(652,352),(652,429),(555,429)],ORANGE,2),
        poly_arrow([(779,352),(779,493),(242,493),(242,529)],ORANGE,2),
        arrow(702,493,702,529,ORANGE,2),node(95,533,294,66,'左区间  (真实 0, 预测 4)',GREEN,18),
        node(555,533,294,66,'右区间  (预测 4, 真实 8)',GREEN,18),
        arrow(730,529,730,359,GREEN,2,'6 5'),text(712,449,'梯度',15,GREEN,700,anchor='end'))
    panel(906,178,634,458,'② 每个节点有哪些监督？','A 预测首动作，S 预测动作之和，M 补中点。')
    table(929,278,[158,170,120,140],[['节点','端点对','动作头','中点头'],['根','真实','A','M'],['非根内点','真实 + 预测','A、S','M'],['一步叶子','真实 + 预测','A、S','无']],54,18,2)
    add(text(931,539,['两组端点的动作损失先相加。每层内按节点取平均，','再按该项有效的层取平均，避免叶子数量压过根。'],17,lh=1.65),
        text(931,608,'M 始终使用递归传来的端点，只预测一次。',17,ORANGE,700))
    takeaway(658,[('首动作 A','区间 [2, 6] 取动作 2','目标再远，先回答此刻该怎么动。'),('动作和 S  ·  只在训练时用','动作 2、3、4、5 先求和','预测和标签都除以 4，再算均方误差。'),('联合目标','三项损失 + 0.09 × SIGReg','对采样的真实特征施加正则，抑制坍塌。')])


def control():
    begin(3,'部署  ·  图 2，式 6，算法 1','目标还没到，为什么下一步就换了目标？','一维教学例。起点 0，终点 8，残差为零，每次最多前进一步。每一行都从刚刚观测到的真实位置出发。')
    panel(60,178,927,454,'① plan(2) 先排好四个目标，再逐步读回位置','蓝点表示当前实际位置，橙圈表示本步目标，绿箭头表示实际动作。')
    for j in range(9):
        x=211+j*88
        add(line(x,295,x,575,LINE,1,'4 4'),ctext(x,279,str(j),17,fill=MUTED))
    for i,(p,x,q,a) in enumerate(rollout(0,8,[2],5)):
        y=324+58*i
        if p: add(rect(75,y-25,888,50,BLUE_LL,'none',0,6))
        add(text(85,y+6,'重新规划' if p else f'动作 {i+1}',18,BLUE if p else INK,700),
            line(211+x*88,y,211+q*88,y,ORANGE,2,'5 5'),circle(211+88*q,y,13,WHITE,ORANGE,3),
            circle(211+x*88,y,10,BLUE,WHITE,1),arrow(224+x*88,y,207+(x+a)*88,y,GREEN,3.5))
    add(text(87,606,'第四步结束时实际在 4。新列表从 4 到 8 重新细分，下一目标是 5。',17,MUTED))
    panel(1005,178,535,454,'② 哪些量会更新？','一个列表内固定目标，每次只读出一个动作。')
    add(node(1032,298,208,59,'当前观测 → f',BLUE,18),node(1293,298,219,59,'取下一目标',ORANGE,18),
        poly_arrow([(1136,357),(1136,388),(1228,388),(1228,418)],BLUE,2),
        poly_arrow([(1403,357),(1403,388),(1318,388),(1318,418)],ORANGE,2),
        node(1145,423,257,62,'A 输出一个动作',GREEN,20),
        arrow(1273,485,1273,529,GREEN,2),node(1145,534,257,60,'环境返回新观测',INK,18),
        poly_arrow([(1145,564),(1061,564),(1061,362)],BLUE,2),
        text(1083,474,'反馈',16,BLUE,600))
    takeaway(656,[('固定深度  ·  plan(0)','只朝最终目标走一次','成功或预算用完就停止，否则再生成列表。'),('固定深度  ·  plan(6)','63 个中点 + 1 个终点','每份列表最多引导 64 次动作。'),('变深度  ·  PLAN(6)','64 + 32 + … + 1 = 127','从深度 6 到 0 各做一份计划，再循环。')])


def depth():
    begin(4,'原生动作头  ·  表 1','迷宫里分得更细有帮助，LIBERO-Goal 在第三轮达到最高均值','同一个模型，只改目标列表。每格为 3 个种子的平均成功率（%），每回合最多 1,000 个动作。深色边框标出列内最高均值。')
    panel(60,178,860,662,'① 逐列找出最合适的执行策略','小写 plan 固定深度，最后一行的大写 PLAN 循环改变深度。底色深浅仅在同一列内比较。')
    for j,name in enumerate(TASKS):
        x=242+162*j
        col=[row[j] for row in NATIVE]
        add(ctext(x+77,300,name,18,weight=700))
        for i,v in enumerate(col):
            y=326+i*61
            high=v==max(col)
            add(rect(x,y,154,53,mix(PANEL,BLUE_L if j!=3 else ORANGE_L,(v-min(col))/(max(col)-min(col))),
                     INK if high else WHITE,2.5 if high else 0,6),
                ctext(x+77,y+26,f'{v:.2f}',21,weight=800 if high else 500))
    for i in range(8):
        add(text(87,360+61*i,f'plan({i})' if i<7 else 'PLAN(6)',19,BLUE if i==7 else INK,700))
    panel(939,178,601,397,'② LIBERO-Goal  ·  固定深度的变化','纵轴为成功率（%），只展示均值。')
    for v in [18,21,24,27,30]:
        y=484-(v-18)*16
        add(text(974,y+6,str(v),16,MUTED),line(1014,y,1492,y,LINE,1,'5 4'))
    for i,row in enumerate(NATIVE[:7]):
        x=1020+i*77
        y=484-(row[3]-18)*16
        if i: add(line(x-77,484-(NATIVE[i-1][3]-18)*16,x,y,ORANGE,3))
        add(circle(x,y,6,WHITE,ORANGE,3),ctext(x,519,str(i),17,weight=600))
        if i in (0,3,6): add(ctext(x-(14 if i==0 else 0),y-(36 if i==0 else 24),f'{row[3]:.2f}',19,fill=ORANGE,weight=700))
    add(ctext(1250,550,'固定深度 k',16,fill=MUTED))
    panel(939,594,601,246,'③ 如何得到摘要中的 11.7 个百分点？')
    add(text(965,682,'+18.80      +10.67      +8.54      +8.60',24,BLUE,750),
        text(965,733,['各列最高均值减去第一行，再对四列等权平均。','若统一用 plan(6)，按表中均值计算约增加 9.95 个百分点。'],17,lh=1.8),
        text(965,813,'每个任务各自选策略，不能当成统一配置的成绩。',17,ORANGE,700))


def representations():
    begin(5,'冻结表示  ·  表 2、3','拿掉规划器，再看编码器给控制器留下了什么','冻结各个编码器，分别训练结构相同的新控制头。它们都看当前图、最终目标和时距条件，执行时不调用中点预测器。')
    panel(60,177,1480,172,'① 保持评测办法一致，比较不同特征')
    for i,(x,w,lab,c) in enumerate([(87,245,'当前图 + 目标图',BLUE),(404,249,'冻结编码器 f',BLUE),(734,347,'新训练的 GC 头 + 时距',GREEN),(1168,345,'直接朝最终目标行动',ORANGE)]):
        add(node(x,253,w,63,lab,c,20))
        if i: add(arrow(x-64,284,x-8,284,MUTED,2))
    panel(60,367,854,472,'② 成功率（%） ·  同一套控制头训练配方','各行是独立训练的控制头。表内为 3 个种子均值。')
    table(86,468,[191,159,129,132,191],[['特征来源',*TASKS]]+[[n,*[f'{x:.2f}' for x in vs]] for n,vs in GC.items()],48,18,5)
    add(text(86,802,'Mid-JEPA 在后三列均值最高。PointMaze 上 LeWM 高出 1.07 个百分点。',18,BLUE,700))
    panel(934,367,606,472,'③ 相对 Direct 的增量（百分点）','每行先做差，最后平均。')
    for i,t in enumerate(TASKS):
        y=484+i*53
        v=GC['Mid-JEPA'][i]-GC['Direct'][i]
        add(text(958,y+21,t,17,INK,600),hbar(1104,y,332,27,v/22,BLUE,f'+{v:.2f}',17))
    add(note(959,707,556,f'等权平均   +{gain(GC["Mid-JEPA"],GC["Direct"]):.4f}   ≈   +13.1 个百分点',BLUE,52,19),
        text(959,807,'原生 A 的对照在上一页，两项平均增益不能相加。',17,ORANGE,700))


def ablation():
    begin(6,'训练消融与读出  ·  表 3、4','动作和只在训练时用，去掉它会损失多少？','各配置从头训练，再冻结编码器、单独训练 GC 头。左侧为成功率，右侧是添加 S 后的变化，差值由作者在舍入前计算。')
    panel(60,177,895,439,'① 同一种架构内比较有无 S（%）','Direct 只用真实端点。Mid-JEPA 在非根节点还使用递归端点。')
    table(84,287,[176,157,157,178,178],[['环境','Direct −S','Direct +S','Mid-JEPA −S','Mid-JEPA +S'],
          ['PointMaze','59.73','62.53','77.73','80.93'],['Ant','76.53','79.73','92.67','94.00'],
          ['Cube','93.60','95.87','99.87','99.73'],['LIBERO-Goal','32.13','38.00','23.67','39.80']],50,18,4)
    add(text(85,583,'LIBERO 上，去掉 S 的 Mid-JEPA 还低于 Direct。完整模型的提升包含多种训练信号。',17,MUTED))
    panel(974,177,566,439,'② 给 Mid-JEPA 加上 S（百分点）','以竖线为零点，橙色表示均值下降。')
    add(line(1160,281,1160,550,FAINT,1.5))
    for j,v in enumerate([3.20,1.33,-0.13,16.13]):
        y=301+j*65
        col=ORANGE if v<0 else BLUE
        add(text(998,y+23,TASKS[j],18,INK,600),rect(1160+min(0,v*17),y,abs(v)*17,30,col,'none',0,1),
            text(1170+max(0,v*17),y+23,f'{v:+.2f}',19,col,700))
    add(text(998,581,'Cube 的均值已接近 100%，提升空间很小。',17,MUTED))
    takeaway(635,[('表 3  ·  Ant 位置误差','0.409  <  0.647',['LeWM 的位置更容易读出。','左为 LeWM，右为 Mid-JEPA。']),('表 3  ·  Ant 关节误差','0.709  >  0.261',['改看关节构型，顺序反过来。','两列均为 MLP 探针的 RMSE。']),('表 3  ·  Ant 首动作误差','1.707  >  1.157',['位置误差更小，首动作误差却更大。','不同读出量的误差不能横向比大小。'])])


def balance():
    begin(7,'理论与局限  ·  图 4，式 7、8','分匀时间能缩短到下个目标的时距，却能保证目标可达吗？','左边只讨论事先排好的真实目标。右边给出多条路径共享首尾的教学反例。两者分别讨论目标的时刻与内容。')
    panel(60,176,793,472,'① 随机挑一个动作，它离下个目标有多远？','8 个动作，分成 4 段。格内为剩余步数，橙色表示超过 2 步。')
    for j,lengths in enumerate([[2,2,2,2],[1,1,1,5]]):
        y=310+j*137
        add(text(89,y-16,'段长    '+'  /  '.join(map(str,lengths)),18,INK,700),
            text(817,y-16,f'超过 2 步    {int(8*tail(lengths,2))}/8',18,ORANGE if j else GREEN,700,anchor='end'))
        start=90
        for n in lengths:
            for t in range(n):
                add(node(start,y,79,61,str(n-t),ORANGE if n-t>2 else BLUE,21))
                start+=86
            start+=15
    add(note(85,557,743,'长段占五步，抽到它的概率是 5/8。八个位置都要等权计入。',BLUE,61,18))
    panel(872,176,668,472,'② 两条可行路线的平均值未必可行','这里假设特征直接表示平面坐标，上下两条路线等概率。')
    maze(904,269,True)
    add(text(904,609,'两个橙点都可达，它们的均值却落在墙里。',19,ORANGE,700))
    takeaway(668,[('真实目标  ·  图 4','24 / 28 组','分段越集中，动作误差总体越高。'),('理论成立的条件','完整状态、马尔可夫充分性','还要求同一时距下的风险不随阶段改变。'),('预测目标  ·  §5','单个中点可能混合多条路线','均分的结论无法保证生成的目标可达。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    art=['<svg xmlns="http://www.w3.org/2000/svg" width="1536" height="1024" viewBox="0 0 1536 1024">',
         rect(0,0,1536,1024,WHITE,'none',0,0),
         rect(736,403,64,202,navy,'none',0,14),
         path('M506 547 H595 Q633 547 633 509 V363 Q633 322 674 322 H862 Q903 322 903 363 V509 Q903 547 941 547 H1030',navy,18),
         circle(506,547,27,navy,navy),circle(1030,547,29,WHITE,navy,12),
         circle(768,322,36,ORANGE,WHITE,9),
         ctext(768,704,'Mid-JEPA',100,fill=navy,weight=800),'</svg>']
    svg=dest/'cover.svg'
    svg.write_text(''.join(art),encoding='utf-8')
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
    for i,draw in enumerate([cover,midpoint_page,training,control,depth,representations,ablation,balance]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
