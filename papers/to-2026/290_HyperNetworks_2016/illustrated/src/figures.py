"""HyperNetworks · run with Python 3. Use --svg-only for vector sources, --wechat for covers, --preview for an index."""
from pathlib import Path
from lib import *

NAMES = ['00-cover', '01-method-overview', '02-static', '03-resnet', '04-dynamic', '05-scaling', '06-hyperlstm', '07-results']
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



def flow(x,y,items,gap=42,h=52,fs=16):
    """Items are (width, label, color) with optional secondary text."""
    for j,(w,label,c,*extra) in enumerate(items):
        if j:
            add(arrow(x-gap+2,y+h/2,x-4,y+h/2,c))
        add(node(x,y,w,h,label,c,fs,*extra))
        x+=w+gap


def mat(x,y,n,m,cell,c,seed=1):
    add(grid(x,y,n,m,cell,lambda i,j:mix(WHITE,c,.13+.8*((i*7+j*5+i*j+seed*3)%13)/12),sw=1.7))


def stats(x,y,w,title,number,lines,c=BLUE,h=198):
    add(card(x,y,w,h,title,accent=c,fill=PANEL),text(x+20,y+88,number,22,INK,800),
        text(x+20,y+133,lines,15,MUTED,lh=1.6))


def cover():
    add(text(60,92,'论文方法图解 · 共 8 张',17,MUTED,700),
        text(60,150,'HyperNetworks',46,INK,800),
        text(60,200,'Using one network to generate the weights',24,INK,700),
        text(60,234,'of another network',24,INK,700),
        text(60,274,'超网络如何让不同层、不同时间步共用一套权重生成规则',19,INK,600),
        text(60,302,'David Ha、Andrew Dai、Quoc V. Le · Google Brain · arXiv 1609.09106v4（2016）· ICLR 2017',13,MUTED),
        rect(60,322,680,214,PANEL,LINE,1.2,12),text(84,356,'一句话',15,weight=700),
        text(84,390,['一个小网络接收一段短向量，算出另一个网络要用的**权重**。',
                     '卷积网络可以给每个卷积核块分配一段固定的编码，让不同层',
                     '共用生成器。循环网络可以根据**当前输入和历史状态**改写编码，',
                     '逐步调节各条计算路径的强弱。两者都靠主任务的误差来训练。',
                     '要判断划不划算，先分清**学了多少个数**和**运行时用了多少个数**。'],16.5,lh=1.6),
        text(60,568,'目录',15,MUTED,700))
    for i,s in enumerate(['方法总览与权重共享','静态生成器的两次投影','卷积核分块与 CIFAR-10',
                          '动态生成器的时间顺序','逐行缩放的等价变换','HyperLSTM 的四路计算','语言、手写与翻译实验']):
        add(text(60+i%2*350,596+i//2*26,f'{i+1:02d}   {s}',14.5))
    add(rect(790,60,750,620,WHITE,LINE,1.2,12),tag(814,82,'静态 · 按卷积核块生成',BLUE))
    for k in range(3):
        y=136+k*53
        add(chip(837,y,77,35,'z_{%d}'%(k+1),BLUE_LL,BLUE,BLUE,16,700),
            arrow(916,y+17,993,y+17,BLUE),arrow(1178,y+17,1242,y+17,ORANGE))
        mat(1248,y-3,3,6,14,ORANGE,k)
        add(text(1352,y+23,'卷积核块 K_{%d}'%(k+1),15,INK,600))
    add(node(997,129,178,154,'共享生成器 g',BLUE,18,'各块有自己的编码'),
        text(836,316,'训练结束后，给定编码就能生成对应的卷积核，可以提前算好。',15,MUTED),
        line(814,344,1516,344,LINE,1,'5 5'),tag(814,364,'动态 · 随上下文调节',GREEN))
    for i in range(3):
        x=840+230*i
        add(node(x,427,168,46,'小 LSTM',BLUE),arrow(x+84,475,x+84,516,ORANGE),
            text(x+93,500,f'缩放 d_{i+1}',14,ORANGE,700),node(x,520,168,46,'主 LSTM',GREEN),
            ctext(x+84,585,f't = {i+1}',13,fill=MUTED))
        if i:
            for y,c in [(450,BLUE),(543,GREEN)]:
                add(arrow(x-60,y,x-4,y,c))
    add(note(814,608,702,'推理时，生成器的参数保持固定，每次算出的缩放向量可以不同。',h=50,size=16))
    for i,(v,desc) in enumerate([('12,544 → 4,244','MNIST 第二层 · 可训练参数（表 7）'),
              ('约 15.1 倍','WRN 40-2 · 原参数量 / 生成版（表 2）'),
              ('1.219 bpc','字符级 PTB · 双层模型测试值（表 3）'),
              ('40.03 BLEU','英语译法语 · 单模型测试值（表 6）')]):
        x=60+375*i
        add(rect(x,712,355,118,PANEL,LINE,1.2,12),text(x+22,762,v,30,BLUE,800),
            text(x+22,796,desc,14,MUTED))


def overview():
    begin(1,'方法总览','网络之间究竟共享了什么？','§ 3、图 9–11 · 横向看三个位置怎样拿到权重，再沿下图的箭头追踪输入和梯度。矩阵色块均为示意。')
    for j,(t,sub,desc) in enumerate([
        ('① 各自学习','每层单独保存一张权重表。','自由度高，参数量跟着位置数增长。'),
        ('② 完全共享','每个时间步直接取同一张权重表。','循环状态会变，基础矩阵在各步相同。'),
        ('③ 共享生成规则','每个位置提供条件，生成器负责产生权重。','更换条件可以换权重，生成规则始终共用。')]):
        x=60+500*j
        add(card(x,176,480,334,t,sub))
        for k in range(3):
            cx=x+90+k*150
            if j==0:
                mat(cx-36,262,3,4,18,MUTED,k)
            elif j==1:
                if k==1:
                    mat(cx-36,262,3,4,18,MUTED,0)
                add(poly_arrow([(x+240,319),(x+240,341),(cx,341),(cx,375)],MUTED) if k!=1 else arrow(cx,319,cx,375,MUTED))
            else:
                add(chip(cx-34,247,68,31,f'z_{k+1}',BLUE_LL,BLUE,BLUE,15,700),
                    arrow(cx,280,cx,294,BLUE),arrow(cx,333,cx,375,ORANGE))
            if j==0:
                add(arrow(cx,319,cx,375,MUTED))
            add(node(cx-55,379,110,44,f'位置 {k+1}',GREEN))
            if k: add(arrow(cx-93,401,cx-59,401,INK))
        if j==2: add(node(x+38,296,404,36,'同一个 g',BLUE))
        add(text(x+20,474,desc,15,INK,500))
    add(card(60,530,870,316,'④ 两条输入路径，一次主任务监督（示意）','蓝色路径产生权重，绿色路径处理样本。虚线沿数据依赖反向传递梯度。'))
    flow(90,628,[(132,'条件 z',BLUE),(156,'超网络 g',BLUE),(148,'权重 W',ORANGE)],54)
    flow(452,739,[(148,'样本 x',GREEN),(127,'主网络',GREEN),(94,'损失',INK)],39)
    add(poly_arrow([(636,654),(703,654),(703,735)],ORANGE),
        poly_arrow([(851,735),(851,610),(354,610),(354,624)],MUTED,1.5,'5 5'),
        text(90,737,['标签只需监督主任务。','梯度经过 W 回到生成器，','也能更新可学习的编码。'],16,lh=1.55),
        card(950,530,590,316,'⑤ 条件从哪里来？'))
    table(970,595,[128,190,232],[['比较项','静态卷积','动态循环'],['条件','可学习的块编码','输入与循环状态'],
          ['输出','完整核块','行缩放和偏置'],['何时变化','跨块','跨样本、跨时间步'],['推理时缓存','可缓存生成的核','仅基础矩阵可复用']],41)
    add(text(972,828,'动态版指论文实际采用的高效方案（式 8、12）。',14,MUTED))


def static():
    begin(2,'静态超网络','4 个数怎样生成 12,544 个卷积权重？',
          '式 1–2、表 7 · MNIST 第二层有 16 个输入通道、16 个输出通道，空间核为 7 × 7。按输入通道拆成 16 份。')
    add(card(60,176,1480,323,'① 从左向右追踪一段 4 维编码，矩阵按逻辑形状排列','第一次投影按输入通道分开，第二次投影对所有通道使用同一组参数。'))
    add(node(90,306,124,72,'z ∈ R⁴',BLUE,20,'4 个可训练数'))
    for j in range(3):
        y=262+61*j
        i=['1','2','16'][j]
        add(poly_arrow([(216,342),(255,342),(255,y+20),(295,y+20)],BLUE) if j!=1 else arrow(216,343,295,343,BLUE),
            node(299,y,174,40,'W_{%s} z + B_{%s}'%(i,i)),arrow(475,y+20,517,y+20,BLUE))
        mat(521,y+7,1,4,25,BLUE,j)
        add(arrow(624,y+20,675,y+20,BLUE),arrow(891,y+20,940,y+20,ORANGE),
            node(944,y,184,40,f'切片 {i}  ·  784 个数',ORANGE,15))
    add(node(679,259,210,170,'共享输出投影',BLUE,18,'4 → 16 × 7 × 7'),path("M1131 282 H1174 V404 H1131 M1131 343 H1174",ORANGE),arrow(1174,343,1215,343,ORANGE))
    mat(1225,252,10,10,18,ORANGE)
    add(text(1425,333,['16 份','叠起来'],15,INK,600),
        text(90,470,'中间只展示第 1、2、16 个通道。',14,MUTED),
        ctext(571,465,'每份 4 维',15,fill=BLUE,weight=700),ctext(1315,465,'16 × 784 = 12,544',16,fill=ORANGE,weight=700),
        card(60,519,746,327,'② 逐项数可训练参数（仅第二层卷积核）'))
    table(80,578,[210,308,188],[['对象','计算','数量'],['块编码 z','1 × 4','4'],['输入端 16 组投影','16 × (4 × 4 + 4)','320'],
        ['共用输出投影','784 × (4 + 1)','3,920'],['合计','4 + 320 + 3,920','4,244']],40,16,4)
    add(text(82,817,'只算生成器是 4,240。连同编码一起训练，才得到表 7 的 4,244。',15,MUTED),
        card(826,519,714,327,'③ 参数少了多少，识别效果变了多少？','测试集共 10,000 张图。蓝色为静态超网络，灰色为普通卷积。'))
    for k,(v,c) in enumerate([(12544,FAINT),(4244,BLUE)]):
        y=621+56*k
        add(text(850,y+21,['直接学习','生成权重'][k],16,INK,600),hbar(957,y,430,28,v/12544,c,f'{v:,}',16,c))
    add(text(850,752,'参数减少约 66.2%（推算）',20,BLUE,800),
        note(848,775,670,'测试错误率从 0.72% 到 0.76%，相差 0.04 个百分点。',ORANGE))


def resnet():
    begin(3,'从一层到 36 层','遇到更宽的卷积层，把小块沿输入和输出通道拼起来',
          '式 3、表 1–2 · Wide ResNet 的三个残差组共 36 个主分支卷积。固定空间核 3 × 3，基本块的输入、输出各 16 通道。')
    add(card(60,176,814,398,'① 32 输入 × 64 输出，需要 2 × 4 个块','每块各用一段 64 维编码，八次调用共享生成器。把每个方块想成 16 × 16 组空间滤波器。'))
    for j in range(8):
        x,y=214+j%4*149,304+j//4*86
        add(box(x,y,138,74,'K_{%d} = g(z_{%d})'%(j+1,j+1),17,BLUE_LL,BLUE,1.3,7,color=BLUE,sub='16 × 16 × 3 × 3'))
    for i in range(4): add(ctext(283+i*149,279,f'输出 {1+i*16}–{16+i*16}',14,fill=MUTED))
    for i in range(2): add(ctext(142,341+i*86,f'输入 {1+i*16}–{16+i*16}',14,fill=MUTED))
    add(note(82,499,770,'8 × 64 = 512 个编码参数，展开为 8 × 2,304 = 18,432 个核权重。生成器另计。'),
        card(894,176,646,398,'② 共享多少块之后才节省参数？（推算）','按式 2 取 d = 64。令 B 为整个网络中共享生成器的基本块总数。'))
    table(916,258,[254,348],[['保留的参数','个数'],['直接保存所有块','2,304 × B'],['输入端投影','16 × 64 × 65 = 66,560'],
            ['输出端投影','144 × 65 = 9,360'],['生成方案合计','75,920 + 64 × B']],41,16,4)
    add(text(918,510,'B ≥ 34',26,BLUE,800),text(1036,508,'生成方案才更省。单独生成左边 8 块反而更贵。',15),
        text(918,549,'这笔账只比较卷积核，省略归一化、分类头和其他层。',14,MUTED),
        card(60,594,878,252,'③ CIFAR-10 测试错误率与参数量（表 2，作者实现）'))
    table(80,651,[202,170,170,150,146],[['配置','原参数量','生成版','原错误率','生成版错误率'],
        ['WRN 40-1','0.563 M','0.097 M','6.73%','8.02%'],['WRN 40-2','2.236 M','0.148 M','5.66%','7.23%']],44,16,2)
    add(text(80,820,'M 表示百万。比较同一宽度的两种训练方案，测试错误率越低越好。',15,MUTED))
    stats(958,594,582,'④ WRN 40-2 的取舍','参数约为原来的 1 / 15.1',['错误率增加 1.57 个百分点。两组训练使用了不同优化器','和学习率日程，参数比例也不能当成运行速度比。'],ORANGE,252)


def dynamic():
    begin(4,'动态超网络','读到一个新字符，先更新哪一个网络？',
          '图 3、式 5–8、作者 supercell.py · 下图按参考代码的执行顺序画出一个时间步。蓝色为小网络，绿色为主网络。')
    add(card(60,176,958,426,'① 在 t 时刻展开一次计算','小网络读取当前字符和上一步主状态，同时保留自己的历史。每次更新都会留下两套状态。'))
    flow(88,268,[(148,'拼接 x_{t} 与 h_{t−1}',BLUE),(176,'小 LSTM',BLUE,'读入自己的旧状态'),
            (143,'新输出 ĥ_{t}',BLUE),(216,'各分支的短向量 z',BLUE)],70,70)
    flow(88,460,[(148,'x_{t} 与 h_{t−1}',GREEN),(176,'主网络投影',GREEN,'输入项和历史项'),
            (143,'逐元素调节',ORANGE),(216,'更新 c_{t} 和 h_{t}',GREEN)],70,70)
    add(poly_arrow([(875,340),(875,397),(602,397),(602,456)],ORANGE,2.1),
        text(715,385,'本步缩放与偏置',15,ORANGE,700),
        text(89,399,'小网络看到的是 h_{t−1}。此时 h_{t} 还没有算出来。',15,MUTED),
        text(89,570,'下一步既要传回主网络的记忆和输出，也要把小网络的记忆和输出传回去。',15,MUTED),
        card(1036,176,504,426,'② 两种写法有一步之差','对照论文公式和第一作者的 TensorFlow 实现。'))
    for k,(s,c,t) in enumerate([('式 6、11 的下标',MUTED,'由上一步小网络的输出产生编码。'),
                                ('参考代码第 302–310 行',BLUE,'先调用小网络，再用刚返回的输出。')]):
        y=260+145*k
        add(text(1058,y,s,16,c,700))
        flow(1058,y+16,[(106,['ĥ_{t−1}','ĥ_{t}'][k],c),(104,'编码 z',c),(140,'本步调节量',ORANGE)],49,43)
        add(text(1058,y+91,t,15,MUTED))
    add(note(1056,529,464,'复现时记录时间下标，避免无意延迟一拍。',ORANGE))
    stats(60,620,476,'③ 参数保持固定','W_{x}、W_{h} 和小网络参数',['推理时没有梯度更新。同一组基础矩阵可以','同时处理一批不同的句子。'],BLUE,226)
    stats(554,620,480,'④ 状态随上下文变化','每个样本各有一对状态序列',['在一个批次中，两条序列即使此刻都读到空格，','先前的状态也可能让缩放向量不同。'],GREEN,226)
    stats(1052,620,488,'⑤ 减少每步生成量','从一整张矩阵到每行一个数',['先算共享矩阵乘法，再逐元素乘缩放向量。','下一页用一个 2 × 2 例子验算。'],ORANGE,226)


def matrix(x,y,vals,c,label):
    w,h=64*len(vals[0]),44*len(vals)
    add(ctext(x+w/2,y-23,label,15,fill=c,weight=700),
        grid(x,y,len(vals),len(vals[0]),64,lambda i,j:mix(WHITE,c,.13+.09*i),
             sw=2,values=vals,vsize=19,cell_h=44))


def scaling():
    begin(5,'逐行缩放','想把矩阵的每一行乘一个数，可以等矩阵乘完再做',
          '式 7–8 · 使用列向量。下面两条路径用同一组 W、x 和 d，暂时略去偏置与非线性。矩阵数值为手算示例。')
    add(card(60,176,938,442,'① 同一个输出，两种计算顺序'))
    for k,y in enumerate([284,479]):
        add(tag(86,y-45,['先改权重','先做投影'][k],ORANGE if not k else GREEN),
            text(90,y+25,['逐行乘 d','先算 Wx'][k],15,INK,700),
            text(90,y+59,'d = (2, 0.5)',15,MUTED))
        matrix(239,y,[['1','2'],['3','4']],BLUE,'基础矩阵 W')
        matrix(416,y,[['2'],['1']],GREEN,'输入 x')
        add(ctext(392,y+44,'、' if k==0 else '×',20,weight=700),arrow(499,y+44,568,y+44,INK))
        if k==0:
            matrix(594,y,[['2','4'],['1.5','2']],ORANGE,'逐行缩放的 W')
            add(ctext(795,y+24,'乘 x',15),arrow(739,y+44,844,y+44,ORANGE))
        else:
            matrix(626,y,[['4'],['10']],GREEN,'投影 Wx')
            add(ctext(795,y+24,'逐项乘 d',15),arrow(706,y+44,844,y+44,ORANGE))
        matrix(875,y,[['8'],['5']],ORANGE,'结果')
    add(line(84,405,974,405,LINE,1,'4 4'),card(1016,176,524,442,'② 为什么相等？','固定输出的第 i 个分量，行系数与求和下标 j 无关。'),
        text(1040,299,'∑_{j} (d_{i} W_{ij}) x_{j}',24,INK,600),
        text(1040,350,'=  d_{i}  ∑_{j} W_{ij} x_{j}',24,ORANGE,700),
        note(1038,386,480,'diag(d) W x  =  d ⊙ (W x)',BLUE,62,20),
        text(1040,491,['第 2 行原来是 (3, 4)，乘 0.5 后变成 (1.5, 2)。','先投影得到 10，再减半也得到 5。'],16,lh=1.7),
        text(1040,574,'缩放保留行内相对比例，无法单独改一个元素。',15,MUTED))
    stats(60,637,482,'③ 完整生成 · 单个循环矩阵','H × H × r = 4,000,000',['假设 H = 1,000，编码维度 r = 4。用 4 张','基矩阵线性组合，计 400 万个系数。'],MUTED,209)
    stats(559,637,482,'④ 逐行缩放 · 同一矩阵','H² + Hr = 1,004,000',['基础矩阵有 100 万个参数，缩放投影另有','4,000 个。每步只需输出 1,000 个缩放值。'],BLUE,209)
    stats(1058,637,482,'⑤ 核对计数范围','单个分支的参数量推算',['都未计偏置、控制器、其他门和中间激活。','这两个数不能直接用来估算整网显存。'],ORANGE,209)


def hyperlstm():
    begin(6,'HyperLSTM','四路计算各有一套调节量，记忆沿原来的路径传递',
          '附录 A.2.2–3、式 9–13 · 放大其中一路。i、f、o 分别控制写入、遗忘和输出，g 给出候选内容。')
    add(card(60,176,915,408,'① 一路的预激活怎样得到？（y 取 i、g、f、o 中的一个）','主网络的两次矩阵投影分别缩放，再加基础偏置和动态偏移。'))
    for k,(left,mid,right) in enumerate([('输入 x_{t}','W_{x} x_{t}','逐项乘 d_{x}'),('历史 h_{t−1}','W_{h} h_{t−1}','逐项乘 d_{h}'),
                ('基础偏置','b_{0}','加动态偏移 Δb')]):
        y=269+89*k
        flow(86,y,[(135,left,GREEN),(136,mid,GREEN),(180,right,ORANGE)],54,49)
        if k==1: add(arrow(648,y+24,711,y+24,INK))
        else: add(poly_arrow([(648,y+24),(730,y+24),(730,362+(18 if k==2 else -18))],INK))
    add(plus_node(730,362,15),arrow(748,362,792,362,INK),node(796,330,152,64,'预激活 y',BLUE,17,'可选层归一化'),
        text(86,549,'橙框中的 d_{x}、d_{h} 和 Δb 都由小 LSTM 输出经各自的短向量产生。四路共 12 组。',15,MUTED),
        card(993,176,547,408,'② 更新记忆 · 按附录式 13 简写','σ 为 sigmoid，g 先经过 tanh。训练时对候选内容使用 dropout。'))
    for k,(s,expr,c) in enumerate([('保留旧记忆','σ(f) ⊙ c_{t−1}',GREEN),('写入新内容','σ(i) ⊙ Dropout(tanh(g))',BLUE)]):
        y=269+79*k
        add(text(1016,y+31,s,16,c,700),node(1147,y,365,51,expr,c,17))
    add(text(1016,450,'c_{t}  =  保留旧记忆  +  写入新内容',19,INK,700),
        text(1016,495,'h_{t}  =  σ(o) ⊙ tanh(LN(c_{t}))',19,INK,700),
        text(1016,548,'关闭层归一化时，去掉这里的 LN。',15,MUTED),
        card(60,602,828,244,'③ 初始缩放为何是 0.1？（附录 A.2.3，r = 4）'))
    flow(82,677,[(150,'小网络输出',BLUE),(160,'编码全为 1',BLUE),(184,'每项乘 0.025',ORANGE),(134,'求和 0.1',ORANGE)],46,58)
    add(text(83,777,['编码投影的初始权重为 0，偏置为 1。缩放投影的初始元素为 0.1 / r。',
                    '偏置分支的末级投影初始化为 0，因此初始动态偏移也是 0。'],15,MUTED,lh=1.6),
        card(906,602,634,244,'④ 字符语言模型的配置（附录 A.3.3–4）'))
    table(926,659,[180,126,116,86,86],[['配置','主单元','小单元','编码维','序列长'],['PTB 基本版',1000,128,4,100],
              ['enwik8',1800,256,64,250],['enwik8 加宽',2048,512,64,300]],40,15,1)


def results():
    begin(7,'序列实验','层归一化在字符预测上有帮助，换成手写轨迹却反过来',
          '表 3–6 · bpc 是预测每个字符平均所需的比特数。字符预测和手写损失越低越好，翻译 BLEU 越高越好。')
    add(card(60,176,805,412,'① 字符级 Penn Treebank · 测试 bpc（表 3）','LN 表示层归一化。下方两行还改变了编码维度或网络深度，保留概率也有变化。'))
    table(80,256,[370,126,120,149],[['模型（主层 1,000 单元）','参数量','验证','测试'],
        ['LSTM','4.25 M','1.347','1.312'],['LN LSTM','4.26 M','1.300','1.267'],
        ['HyperLSTM','4.91 M','1.296','1.265'],['LN HyperLSTM','4.92 M','1.281','1.250'],
        ['LN HyperLSTM · 16 维编码','5.06 M','1.263','1.233'],['双层 LN HyperLSTM','14.41 M','1.245','1.219']],40,15,4)
    add(text(82,566,'同宽度下，加入 LN 后 HyperLSTM 的测试 bpc 降低 0.015。',15,MUTED),
        card(883,176,657,412,'② enwik8 · 测试 bpc（表 4）','只比较 1,800 个主单元的模型。圆点越靠左越好。'))
    for j in range(4):
        x=1148+j*110
        add(line(x,295,x,490,LINE,1,'3 4'),ctext(x,267,f'{1.34+.05*j:.2f}',14,fill=MUTED))
    for i,(s,v) in enumerate([('LSTM · 无循环 dropout',1.470),('LN LSTM',1.402),('HyperLSTM',1.391),('LN HyperLSTM',1.353)]):
        x,y=1148+(v-1.34)*2200,310+i*55
        c=BLUE if i>=2 else MUTED
        add(text(905,y+5,s,15,c,600),line(1148,y,x,y,c,2),circle(x,y,6,c,c),text(x+12,y+5,f'{v:.3f}',15,c,700))
    add(note(904,516,614,'增至 2,048 个主单元时达到 1.340 bpc，参数为 26.54 M。'),
        card(60,606,727,240,'③ IAM 在线手写 · 验证集 log-loss（表 5，nats）'))
    table(80,663,[340,146,201],[['900 主单元','参数量','验证损失'],['LSTM','3.36 M','−1,055'],
            ['HyperLSTM','3.94 M','−1,162'],['LN HyperLSTM','3.95 M','−1,067']],34,15,2)
    add(text(82,827,'此处没有独立测试集。损失与字迹是否美观也要分开判断。',14,MUTED),
        card(805,606,735,240,'④ WMT 2014 英译法 · GNMT WPM-32K（表 6）'))
    table(825,663,[331,175,189],[['模型','测试 BLEU','对数困惑度'],['单个 LSTM 模型','38.95','1.027'],
        ['单个 HyperLSTM 模型','40.03','0.993'],['8 个 LSTM 模型集成','40.35','—']],34,15,2)
    add(text(826,827,'单模型提高 1.08 BLEU，集成结果另列。优化方案也有差异。',14,MUTED))


def wechat_cover():
    dest=Path(__file__).resolve().parents[2]/'wechat'/'src'
    dest.mkdir(parents=True,exist_ok=True)
    navy='#1f4e9e'
    art=['<svg xmlns="http://www.w3.org/2000/svg" width="1536" height="1024" viewBox="0 0 1536 1024">',
         rect(0,0,1536,1024,WHITE,'none',0,0)]
    for x,ys in [(515,[395,545]),(638,[333,470,607])]:
        for y in ys:
            for ty in ([333,470,607] if x==515 else [410,530]):
                art.append(line(x,y,x+123,ty,navy,8))
    for x,ys in [(515,[395,545]),(638,[333,470,607]),(761,[410,530])]:
        for y in ys:
            art.append(circle(x,y,23,WHITE,navy,10))
    art.append(path('M818 470 H884 M862 448 L884 470 L862 492',GREEN,11))
    for i in range(4):
        for j in range(3):
            art.append(rect(928+j*58,359+i*58,45,45,[ORANGE,ORANGE_L,'#FB923C'][(i+j*i+j*2)%3],'none',0,7))
    art.extend([ctext(768,755,'HyperNetworks',78,fill=navy,weight=800,family='Noto Sans, Arial, sans-serif'),'</svg>'])
    svg,png=dest/'cover.svg',dest/'cover-generated.png'
    svg.write_text(''.join(art),encoding='utf-8')
    if '--svg-only' not in sys.argv:
        raster(str(svg),str(png),1536,1024)
        crop=Path.home()/'.codex/skills/wechat-article/scripts/make_cover.py'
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
    for i,draw in enumerate([cover,overview,static,resnet,dynamic,scaling,hyperlstm,results]):
        P.clear()
        draw()
        add(footer(i))
        render(NAMES[i],''.join(P))
    if '--wechat' in sys.argv:
        wechat_cover()
    if '--preview' in sys.argv and '--svg-only' not in sys.argv:
        preview()
