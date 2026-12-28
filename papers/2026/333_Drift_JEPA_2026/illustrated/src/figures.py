"""Drift-JEPA · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ['00-cover', '01-loop', '02-excess', '03-pool', '04-risk', '05-recovery', '06-results', '07-evidence']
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
import drift_jepa_minimal as demo


def chain(x, y, labels, widths, colors, gap=58, h=74):
    for j, (label, w, color) in enumerate(zip(labels, widths, colors)):
        if j:
            add(arrow(x-gap+8, y+h/2, x-8, y+h/2, MUTED, 2.6))
        add(node(x, y, w, h, label, color, 20))
        x += w+gap


def tracks(x, y, corrected):
    """Conceptual feature paths. Points correspond to equal forecast horizons."""
    ys = [0, -12, -30, -36, -22, 8, 19]
    errors = [0, 10, 21, 28, 22, 18, 15] if corrected else [0, 10, 32, 51, 76, 101, 122]
    color = GREEN if corrected else ORANGE
    for i in range(7):
        a = x + 88*i
        add(line(a, y+ys[i], a, y+ys[i]+errors[i], LINE, 2, '4 4'))
    for offsets, col in [([0]*7, BLUE), (errors, color)]:
        points = [(x+88*i, y+ys[i]+offsets[i]) for i in range(7)]
        add(path('M'+' L'.join(f'{a} {b}' for a,b in points), col, 4))
        for a,b in points:
            add(circle(a,b,7,WHITE,col,3))
    add(circle(x,y,9,BLUE,WHITE,2))


def cover():
    add(text(60,84,'论文方法图解  ·  共 8 张',18,MUTED,700),text(60,148,'Drift-JEPA',54,INK,800),
        text(60,202,['Drift-Aware Joint-Embedding Predictive','World Models for Long-Horizon Visual Planning'],26,INK,700),
        text(60,290,'机器人只走一步，为什么还要练习预测第十二步？',24,INK,700),
        text(60,329,'Yin et al.  ·  香港科技大学（广州）、清华大学  ·  2026.12',17,MUTED),
        rect(60,359,692,187,PANEL,LINE,1.4,12),text(83,399,'一句话',18,INK,700),
        text(83,442,['把同一串动作演算两遍，找出哪些位置在连续预测时','多出了误差。训练时重放相似的偏移，让预测器从有偏的','输入继续预测下一步。规划时只留下练过的预测器。'],21,INK,500,lh=1.6),
        text(60,590,'目录',18,MUTED,700))
    for i,s in enumerate(['只执行第一步的规划器','两条支路怎样量漂移','经验池里留什么','谁来选择易错位置','恢复的目标在哪一帧','六项规划成绩','消融与留出窗口']):
        add(text(60+345*(i%2),626+32*(i//2),f'{i+1:02d}   {s}',18,INK,500))
    add(rect(790,60,750,676,WHITE,LINE,1.5,12),
        text(820,105,'同一段动作下的特征轨迹  ·  示意',22,INK,700),
        text(820,143,'蓝线连接逐帧观测的编码，圆点表示相同的预测时距。',18,MUTED),
        tag(823,176,'第一阶段  ·  偏差逐步放大',ORANGE,size=17,h=32))
    tracks(865,273,False)
    add(line(820,448,1510,448,LINE,1.5,'6 6'),tag(823,472,'恢复训练后  ·  后段更接近观测',GREEN,size=17,h=32))
    tracks(865,590,True)
    add(note(820,656,688,'两次推演均从同一个真实起点出发，途中不再接收新观测。',GREEN,54,18))
    for i,(value,desc) in enumerate([('69.9%','六项规划成功率均值 · 表 1'),('+22.2 个百分点','六项均值相对 JEPA-WM'),('216 / 256','第 12 步误差变小的窗口 · 图 7'),('0 个','部署时新增的纠偏模块')]):
        x=60+374*i
        add(rect(x,760,358,87,PANEL,LINE,1,10),text(x+17,798,value,27,BLUE,700),text(x+17,830,desc,16,MUTED))


def loop():
    begin(1,'方法总览  ·  图 1、2、5，式 2','只执行第一步，却要用整条想象轨迹来选它','离线训练时有完整录像可查。开始比较两串候选动作时，机器人只有当前观测和目标图。')
    panel(60,177,790,459,'① 下一次预测的输入从哪里来？','蓝色为相机观测的编码，橙色为模型自己的预测。下图省略动作和历史窗口。')
    add(text(87,341,'干净输入',20,BLUE,700),text(87,502,'连续预测',20,ORANGE,700))
    for i in range(3):
        x=198+212*i
        add(node(x,305,73,55,f'观测 {i}',BLUE,16),
            arrow(x+79,332,x+113,332,MUTED,2),ctext(x+96,312,'F',16,fill=MUTED),
            node(x+120,305,73,55,f'预测 {i+1}',ORANGE,16))
    add(text(201,401,'每一对都从观测重新起步。',18,MUTED))
    chain(198,467,['观测 0','预测 1','预测 2','预测 3'],[106]*4,[BLUE,ORANGE,ORANGE,ORANGE],gap=64,h=55)
    for i in range(3):
        add(ctext(336+170*i,473,'F',16,fill=MUTED))
    add(text(201,566,'第二次开始，预测会改变后续输入。',18,MUTED))
    panel(872,177,668,459,'② 在线规划  ·  CEM','交叉熵方法反复采样，保留预测终点离目标较近的候选。')
    add(rect(902,282,606,224,PANEL,LINE,1.2,8),rect(1187,348,31,158,MUTED,'none',0,2))
    for i in range(6):
        add(path(f'M960 433 Q{1060+i*12} {297+i*13} {1155+i*5} {304+i*6} T{1340+i*19} {375+i*10}',BLUE,2,opacity=.24))
    add(path('M960 433 C1145 162 1280 361 1422 420',GREEN,4,arrow=True),
        line(960,433,1184,433,ORANGE,3,'8 8'),circle(960,433,11,BLUE,WHITE,2),
        circle(1444,423,13,WHITE,BLUE,4),text(930,477,'起点',18),text(1420,477,'目标',18),
        text(905,548,'Wall 任务示意。绿线绕过墙，橙线抵达墙边。',19,INK,600),
        text(905,591,'执行选中方案的首个动作，看到新画面后再规划。',18,MUTED))
    takeaway(659,[('阶段一  ·  学动力学','冻结视觉编码器','从真实历史学习下一步。'),('离线测量  ·  固定经验池','同一动作串跑两遍','第 6、9、12 步分别比较。'),('阶段二  ·  练习恢复','有选择地扰动输入','用干净的未来状态监督预测。'),('部署  ·  沿用 CEM','候选按终点距离排序','经验池和估计器都已移除。')])


def excess():
    begin(2,'配对误差  ·  式 3–5','误差最大的位置，未必最容易受前一步牵连','固定模型、起点、动作与目标时刻。每个位置先跨特征通道算均方根误差，再做差并截去负数。')
    panel(60,175,718,461,'① 同一时刻，两种输入','AR 续写自己的预测。TF 每一步都从观测重新出发。')
    for j,(label,col) in enumerate([('AR',ORANGE),('TF',BLUE)]):
        y=305+137*j
        add(text(87,y+37,label,22,col,700))
        chain(149,y,['上一步预测' if not j else '上一步观测','预测器 F','本步预测'],[155,125,145],[col,INK,col],gap=64,h=60)
        add(text(327,y-12,'同一动作',16,MUTED),arrow(712,y+30,747,y+30,col,2))
    add(note(84,549,669,'两份预测都与本步观测编码比较，得到 e_{AR} 与 e_{TF}。',BLUE,59,19))
    panel(798,175,742,461,'② 四个位置的误差  ·  手算示例','灰条为 TF，橙条为 AR。最右侧显示正超额 d。')
    rows=[demo.measure(*v) for v in zip(demo.AR,demo.TF,demo.TARGET)]
    for i,(a,b,d,_) in enumerate(rows):
        y=284+74*i
        if i==1:
            add(rect(820,y-8,698,71,GREEN_LL,'none',0,7))
        add(text(847,y+34,'ABCD'[i],23,INK,700),hbar(907,y,390,19,b/3,FAINT,f'{b:.1f}',17),
            hbar(907,y+26,390,19,a/3,ORANGE,f'{a:.1f}',17),
            text(1386,y+34,f'+{d:.1f}',25,GREEN if i==1 else INK,700))
    add(text(825,607,'A 的总误差最大，B 的额外误差最大。',19,GREEN,700))
    takeaway(659,[('A  ·  两条路都难','3.0 − 2.9 = 0.1','即使用真实上一帧也很难预测。'),('B  ·  反馈影响大','2.0 − 0.4 = 1.6','连续预测让这个位置的误差明显增加。'),('C  ·  正部截断','max(1.0 − 1.2, 0) = 0','截断为零也可能存在非零的向量偏移。')])
def pool():
    begin(3,'固定经验池  ·  式 5、6、9','先记下哪里容易偏，再记下它往哪边偏','每个样本保留多个时距的相对风险和带符号残差。后训练时按上下文和动作检索，池内记录保持不变。')
    panel(60,177,760,464,'① 同一段录像的三个时距  ·  示意','格子代表位置。橙色越深，正超额在该时距内的排名越高。')
    for j,k in enumerate([6,9,12]):
        x=98+j*241
        add(ctext(x+101,297,f'h = {k}',22,fill=INK,weight=700),
            grid(x,322,8,8,25,lambda r,c:mix(ORANGE_LL,ORANGE,math.exp(-((r-2-j)**2+(c-2-1.5*j)**2)/3)),sw=2))
    add(note(86,555,708,'按时距分别排名。不同图上的同一种橙色可以对应不同的误差值。',ORANGE,61,18))
    panel(840,177,700,464,'② 哪条经验离当前片段更近？','算例中上下文权重为 0.7，动作权重为 0.3。两列相似度均为余弦值。')
    scores=demo.match((1,0),(1,0))
    table(867,289,[112,195,178,132],[['经验','上下文相似度','动作相似度','得分'],
          ['甲','1.0','0.4',f'{scores[0]:.2f}'],['乙','0.6','1.0',f'{scores[1]:.2f}']],59,20,1)
    add(text(870,523,'甲胜出，取出各时距的风险图和偏移向量。',20,BLUE,700),
        text(870,569,['若改成两项各占一半，甲得 0.70，乙得 0.80。','同一个片段会检索到另一条经验。'],18,MUTED,lh=1.55))
    takeaway(664,[('相对风险 q  ·  监督估计器','B 排第一，D 排第二','上页四个位置按正超额从高到低排列。'),('带符号残差 Δz  ·  用于回放','B 的两个通道为 (+2, −2)','方向来自 AR 预测减观测，保留每个通道。'),('汇总图 G  ·  描述历史风险','按 ρ 加权各时距的排名','训练时另用可学习权重 α 合成选择分数。')])


def risk():
    begin(4,'风险估计  ·  图 4，式 7–10','经验池提供监督，当前动作决定哪些位置值得练习','一张风险图给每个位置一个相对分数。右侧是教学算例，暂把随机扰动置零，以便复算。')
    panel(60,175,680,468,'① 条件估计器怎样学习？','短推演的每个位置都有一组分数，分别对应三个时距。')
    for i,t in enumerate(['预测特征','前缀上下文','对齐动作']):
        x=92+i*216
        add(node(x,287,179,55,t,BLUE,20),arrow(x+89,347,x+89,381,BLUE,2.4))
    add(node(92,390,611,62,'投影后相加，送入估计器',INK,21),
        arrow(236,459,236,509,INK,2.5),node(92,518,285,69,'每个位置的 logits',ORANGE,20),
        node(458,518,245,69,'检索到的排名 q',GREEN,20),
        arrow(451,553,385,553,GREEN,2.5),
        ctext(398,615,'对 logits 取 sigmoid，再用 Smooth L1 对照排名。',18,fill=MUTED))
    panel(760,175,780,468,'② 先合并分数，再选一个位置','三列 logits 分别乘 0.2、0.3、0.5 后相加。此例 k = 1。')
    rows=[['位置','h = 6','h = 9','h = 12','加权分数','掩码']]
    scores=[demo.dot(r,demo.WEIGHTS) for r in demo.LOGITS]
    for name,r,s,m in zip('ABCD',demo.LOGITS,scores,demo.hard_mask(scores,1)):
        rows.append([name,*r,f'{s:.1f}',m])
    table(789,282,[98,105,105,128,160,116],rows,53,20,2)
    add(note(789,566,716,'B 得 2.3 分。训练用 Gumbel top-k，实际选择带有随机性。',BLUE,54,18))
    takeaway(663,[('直接监督  ·  正常梯度','让估计器记得历史上哪里容易偏','风险目标来自匹配的经验，按时距分开监督。'),('恢复分支  ·  反转梯度','让估计器挑出更难恢复的位置','反向经过掩码时使用替代梯度。'),('共享预测器  ·  正常梯度','让预测器学会应付这些偏移','恢复损失对预测器仍按最小化方向更新。')])


def recovery():
    begin(5,'恢复训练  ·  式 11–13','改动这一帧的输入，预测下一步的干净状态','以回放分支为例。特征坐标是手算值，橙色表示被选中的位置，蓝色表示保留原输入的位置。')
    panel(60,177,758,466,'① 只在 B 处叠加有方向的偏移','当前短推演中的 B 为 (5, 4)，从经验甲取出同位置的残差 (+2, −2)。')
    for i,color in enumerate([BLUE,ORANGE]):
        x=102+408*i
        add(ctext(x+132,300,['原输入','回放后'][i],21,fill=color,weight=700))
        for j,t in enumerate(['A   (1, 1)','B   (7, 2)' if i else 'B   (5, 4)','C   (1, 0)','D   (2, 3)']):
            add(node(x+137*(j%2),331+90*(j//2),128,81,t,color if j==1 else BLUE,20))
    add(arrow(379,372,498,372,ORANGE,3),ctext(439,345,'(+2, −2)',19,fill=ORANGE,weight=700),
        note(86,548,706,'加上的是二维向量。正超额 1.6 只用于衡量风险。',ORANGE,64,19))
    panel(838,177,702,466,'② 预测目标在哪一帧？','同一个预测器接收干净前缀、扰动后的推演状态及动作。')
    chain(866,298,['前缀与输入','预测器 F','下一步预测'],[178,155,190],[ORANGE,INK,BLUE],gap=59,h=67)
    add(node(866,442,178,69,'下一步观测',GREEN,20),arrow(1051,476,1094,476,GREEN,2.4),
        node(1103,442,155,69,'冻结编码器',GREEN,20),arrow(1265,476,1308,476,GREEN,2.4),
        node(1317,442,190,69,'干净目标',GREEN,20),arrow(1412,373,1412,434,INK,2.4),
        text(1301,411,'计算误差',18,INK,600),
        text(866,564,['选中位置要恢复，其他位置也要保持一致。','机器人自身的状态预测另计一项损失。'],19,MUTED,lh=1.65))
    takeaway(664,[('四种扰动  ·  每个选中位置采样','回放、高斯、丢弃、掩码向量','只有回放直接携带历史偏移的方向。'),('四项训练信号  ·  共同优化','干净预测、短推演、恢复、风险','后训练保留从干净输入做预测的能力。'),('在线推演  ·  移除辅助分支','只调用训练好的预测器','不查询经验池，也不再人为扰动输入。')])


def results():
    begin(6,'六项规划实验  ·  表 1','六项均值提高 22.2 个百分点，关门和推块的差距有多大？','三种方法使用相同的冻结 DINOv2 ViT-S/14 编码器和 CEM 参数。表中为三次评测种子的均值 ± 标准差，单位为 %。')
    panel(60,176,862,481,'① 逐项比较规划成功率','前四项来自 Meta-World，最后两项分别是平面推块和两室导航。')
    table(81,272,[224,184,182,226],[['任务','DINO-WM','JEPA-WM','Drift-JEPA']]+
          [[name]+[f'{a:.1f} ± {b:.1f}' for a,b in vals] for name,*vals in demo.RESULTS],51,19)
    panel(940,176,600,481,'② 相对 JEPA-WM 的增益','每一行均用最右列减去中间的 JEPA-WM 列，单位为百分点。')
    for i,(name,_,(a,_),(b,_)) in enumerate(demo.RESULTS):
        y=337+i*51
        add(text(965,y+17,['到达','绕墙到达','隔墙按键','关门','推块','两室导航'][i],18,INK,600),
            hbar(1080,y,355,22,(b-a)/45,GREEN if i==3 else BLUE,f'+{b-a:.1f}',18))
    add(line(1080,319,1080,630,LINE,1.5))
    for v in (0,15,30,45):
        add(ctext(1080+355*v/45,298,str(v),16,fill=MUTED))
    takeaway(676,[('六项等权  ·  论文报告','69.9%','平均各任务成功率，每项权重相同。'),('逐项取更强基线  ·  据表推算','平均优势约 21.05 个百分点','按键任务上 DINO-WM 的均值更高。'),('训练轮数  ·  仅 Meta-World','两阶段共 2 轮，对照各 50 轮','每轮的计算不同，不能按比例换算耗时。')])


def evidence():
    begin(7,'证据边界  ·  图 6、7','少练一项会怎样？第十二步的预测又准了多少？','左侧更换训练方法并执行任务。右侧固定动作，只看预测与观测的距离。两边的分母和单位不同。')
    panel(60,176,708,476,'① 三项消融  ·  平均规划成功率','Reach、Reach-Wall、Button-Press-Wall。各行单独与完整模型比较。')
    for i,(label,v) in enumerate([('完整方法',70.7),('固定扰动位置',52.7),('只用一个时距',48.7),('去掉恢复训练',41.3)]):
        y=289+i*65
        add(text(85,y+24,label,19,INK,600),hbar(242,y,520,32,v/100,BLUE if not i else FAINT,f'{v:.1f}%',20))
    add(note(85,560,656,'去掉恢复训练后，三项均值下降 29.4 个百分点。',BLUE,62,19))
    panel(788,176,752,476,'② 隔墙按键  ·  第 12 步的潜空间距离','与第一阶段预测器配对比较。每格代表一个留出窗口，按结果排列。')
    add(grid(819,290,16,16,20,lambda r,c:GREEN if 16*r+c<216 else LINE,sw=2),
        text(1175,331,'216 / 256',39,GREEN,700),text(1175,374,'84.4% 的窗口误差变小',22,INK,700),
        text(1175,415,'其余 40 个窗口未见改善。',18,MUTED),
        line(1175,444,1506,444,LINE,1.2),text(1175,492,'平均配对降幅  0.320',22,INK,700),
        text(1175,536,['95% 自助法区间','[0.277, 0.362]'],19,MUTED,lh=1.55))
    takeaway(673,[('图 6  ·  对照口径','三项均值 70.7%','独立消融，不能把三项降幅加起来。'),('图 7B  ·  改善最大的窗口','4.906 → 3.743','这个窗口下降 23.7%，仅作个例展示。'),('图 7C  ·  全部留出窗口','216 个窗口预测得更准','固定动作下的误差改善不等于任务成功。')])


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(exist_ok=True,parents=True)
    navy='#1f4e9e'
    P.clear()
    add(path('M562 425 C665 425 728 275 966 326',ORANGE,10,dash='17 19'),
        path('M562 425 C710 425 723 522 961 425',navy,14),
        circle(562,425,20,navy,navy),circle(965,425,32,WHITE,navy,11),
        circle(965,425,12,navy,navy),circle(965,326,15,ORANGE,ORANGE),
        ctext(768,601,'Drift-JEPA',102,fill=navy,weight=800))
    art=[document(''.join(P),1536,1024)]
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
    for i,draw in enumerate([cover,loop,excess,pool,risk,recovery,results,evidence]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
